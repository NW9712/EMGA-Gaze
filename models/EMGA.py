import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.callbacks import LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
import torch
import torch.nn as nn
import timm
import menpo.io as mio
import matplotlib.pyplot as plt
from torch.distributions import MultivariateNormal,Normal

# 坐标系描述：
# 右手系，x轴朝右，y轴朝下
# pitch -- 绕x轴旋转 -- 顺时针为正
# yaw   -- 绕y轴旋转 -- 顺时针为正
# phi   -- 绕z轴旋转 -- 顺时针为正

class EMGA(pl.LightningModule):
    def __init__(self, backbone='resnet18d', epoch=40, args=None, drop_rate = 0., res_eyes_path='assets/eyes3d.pkl'):
        super().__init__()
        self.args = args
        self.save_hyperparameters(args)
        if self.args.pretrain:
            self.backbone = timm.create_model(backbone, num_classes=18, drop_rate=self.args.dropout, pretrained=True,
            pretrained_cfg_overlay=dict(file=self.args.pretrain_filepath[self.args.pretrain_dataset][self.args.backbone]))
        else:
            self.backbone = timm.create_model(backbone, num_classes=18, drop_rate=self.args.dropout,pretrained=False)
        # for name, param in self.backbone.named_parameters():
        #     if param.requires_grad:
        #         print(name, param.data)
        # print(self.backbone.default_cfg)

        self.loss_num = self.args.is_loss_gaze + self.args.is_loss_iris + self.args.is_loss_dst + self.args.is_loss_gauss

        self.weigh = torch.nn.Parameter(torch.ones(self.loss_num,requires_grad=True))

        self.gauss_loss = GaussianLoss(self.args.is_gauss_mu_learnable,self.args.is_gauss_sigma_learnable,
                                       self.args.gauss_mu, self.args.gauss_sigma)

        self.epoch = epoch

        # 加载眼球三维模型坐标
        eye_mean=mio.import_pickle(res_eyes_path)
        self.iris_idx_481=eye_mean['mask481']['idxs_iris']

        # 交换顺序是为了与标签的顺序一致，轮廓点顺序请参照Dataset.py
        self.iris_right_points = 0.2 * torch.tensor(eye_mean['left_points'][self.iris_idx_481],dtype=torch.float32)
        self.iris_left_points = 0.2 * torch.tensor(eye_mean['right_points'][self.iris_idx_481],dtype=torch.float32)
        self.input_shape = 224
        self.iris_radius_pixel_160x160 = 8

        # 原坐标为[num, (y, x, z)]，变化为[num, (x, y, z)], 并将坐标置零   num = 8
        self.iris_right_points = self.iris_right_points[:, [1, 0, 2]]
        self.iris_left_points = self.iris_left_points[:, [1, 0, 2]]
        self.iris_right_points[:, 2] = 0.0
        self.iris_left_points[:, 2] = 0.0

    def training_step(self, batch, batch_idx):
        # img:      [bs, 3, 224, 224]
        # gaze_gt:  [bs, 2]  --> [pitch,yaw]
        # iris_xy:  [18, 2]  --> [right points + left points]

        img, gaze_gt, iris_xy, id = batch
        geo_params = self.backbone(img)

        iris_xy_hat, iris_right_center_hat,iris_left_center_hat = self.geometric_transform(geo_params)

        optical_left = geo_params[:, 8:10]   # [pitch,yaw]
        optical_right = geo_params[:, 11:13]  # [pitch,yaw]

        visual_left = optical_left + geo_params[:, 14:16]  # [pitch,yaw]
        visual_right = optical_right + geo_params[:, 16:18]  # [pitch,yaw]

        pitch_left, yaw_left = visual_left[:,0],visual_left[:,1]
        z_vec_left,x_vec_left,y_vec_left = -torch.cos(pitch_left)*torch.cos(yaw_left), torch.cos(pitch_left)*torch.sin(yaw_left), -torch.sin(pitch_left)

        pitch_right, yaw_right = visual_right[:,0], visual_right[:,1]
        z_vec_right,x_vec_right,y_vec_right = -torch.cos(pitch_right)*torch.cos(yaw_right), torch.cos(pitch_right)*torch.sin(yaw_right), -torch.sin(pitch_right)

        gaze_final, gaze_origin_batch, gaze_target_batch, dst_batch, rad_left_right_visual_axis = self.compute_intersection_batch(iris_left_center_hat,torch.concat([x_vec_left.unsqueeze(dim=-1),y_vec_left.unsqueeze(dim=-1),z_vec_left.unsqueeze(dim=-1)],dim=-1),
                                                     iris_right_center_hat,torch.concat([x_vec_right.unsqueeze(dim=-1),y_vec_right.unsqueeze(dim=-1),z_vec_right.unsqueeze(dim=-1)],dim=-1),
                                                     visual_left, visual_right)

        loss_gaze, loss_iris, loss_dst,loss_gauss, mae_angle = self.cal_loss(gaze_final, gaze_gt, iris_xy_hat, iris_xy, dst_batch, rad_left_right_visual_axis)

        loss_components = []
        i = 0
        training_log_dict = {}
        if self.args.is_loss_gaze:
            loss_components.append(loss_gaze)
            training_log_dict.update({'weigh_gaze': self.weigh[i],'train_loss_gaze': loss_gaze})
            i+=1
        if self.args.is_loss_iris:
            loss_components.append(loss_iris)
            training_log_dict.update({'weigh_iris': self.weigh[i],'train_loss_iris': loss_iris})
            i+=1
        if self.args.is_loss_dst:
            loss_components.append(loss_dst)
            training_log_dict.update({'weigh_dst': self.weigh[i],'train_loss_dst': loss_dst})
            i+=1
        if self.args.is_loss_gauss:
            loss_components.append(loss_gauss)
            training_log_dict.update({'weigh_gauss': self.weigh[i],'train_loss_gauss': loss_gauss})
            i+=1
        assert len(loss_components)>0

        total_loss = 0.0
        for i,l in enumerate(loss_components):
            total_loss+=(0.5/(self.weigh[i]**2)*l+torch.log(1+self.weigh[i]**2))
        # for i,l in enumerate([loss_gaze, loss_iris,loss_kappa_regul, loss_dst]):
        #     total_loss+=(torch.exp(-self.weigh[i])*l+self.weigh[i])

        training_log_dict.update({'train_total_loss': total_loss, 'train_mae_angle': mae_angle})

        self.log_dict(training_log_dict, on_step=True)

        return total_loss

    def validation_step(self, batch, batch_idx):
        img, gaze_gt, iris_xy, id = batch
        geo_params = self.backbone(img)

        iris_xy_hat, iris_right_center_hat,iris_left_center_hat = self.geometric_transform(geo_params)

        optical_left = geo_params[:, 8:10]   # [pitch,yaw]
        optical_right = geo_params[:, 11:13]  # [pitch,yaw]

        visual_left = optical_left + geo_params[:, 14:16]  # [pitch,yaw]
        visual_right = optical_right + geo_params[:, 16:18]  # [pitch,yaw]

        pitch_left, yaw_left = visual_left[:,0],visual_left[:,1]
        z_vec_left,x_vec_left,y_vec_left = -torch.cos(pitch_left)*torch.cos(yaw_left), torch.cos(pitch_left)*torch.sin(yaw_left), -torch.sin(pitch_left)

        pitch_right, yaw_right = visual_right[:,0], visual_right[:,1]
        z_vec_right,x_vec_right,y_vec_right = -torch.cos(pitch_right)*torch.cos(yaw_right), torch.cos(pitch_right)*torch.sin(yaw_right), -torch.sin(pitch_right)

        gaze_final, gaze_origin_batch, gaze_target_batch, dst_batch, rad_left_right_visual_axis = self.compute_intersection_batch(iris_left_center_hat,torch.concat([x_vec_left.unsqueeze(dim=-1),y_vec_left.unsqueeze(dim=-1),z_vec_left.unsqueeze(dim=-1)],dim=-1),
                                                     iris_right_center_hat,torch.concat([x_vec_right.unsqueeze(dim=-1),y_vec_right.unsqueeze(dim=-1),z_vec_right.unsqueeze(dim=-1)],dim=-1),
                                                     visual_left, visual_right)

        loss_gaze, loss_iris, loss_dst,loss_gauss, mae_angle = self.cal_loss(gaze_final, gaze_gt, iris_xy_hat, iris_xy, dst_batch, rad_left_right_visual_axis)

        self.log_dict({'val_mae_angle': mae_angle}, on_step=False, on_epoch = True)
        return mae_angle

    def forward(self, img):
        geo_params = self.backbone(img)

        iris_xy_hat, iris_right_center_hat, iris_left_center_hat = self.geometric_transform(geo_params)

        optical_left = geo_params[:, 8:10]  # [pitch,yaw]
        optical_right = geo_params[:, 11:13]  # [pitch,yaw]

        visual_left = optical_left + geo_params[:, 14:16]  # [pitch,yaw]
        visual_right = optical_right + geo_params[:, 16:18]  # [pitch,yaw]

        pitch_left, yaw_left = visual_left[:, 0], visual_left[:, 1]
        z_vec_left, x_vec_left, y_vec_left = -torch.cos(pitch_left) * torch.cos(yaw_left), torch.cos(
            pitch_left) * torch.sin(yaw_left), -torch.sin(pitch_left)

        pitch_right, yaw_right = visual_right[:, 0], visual_right[:, 1]
        z_vec_right, x_vec_right, y_vec_right = -torch.cos(pitch_right) * torch.cos(yaw_right), torch.cos(
            pitch_right) * torch.sin(yaw_right), -torch.sin(pitch_right)

        gaze_final, gaze_origin_batch, gaze_target_batch, dst_batch, rad_left_right_visual_axis = self.compute_intersection_batch(
            iris_left_center_hat,
            torch.concat([x_vec_left.unsqueeze(dim=-1), y_vec_left.unsqueeze(dim=-1), z_vec_left.unsqueeze(dim=-1)],
                         dim=-1),
            iris_right_center_hat,
            torch.concat([x_vec_right.unsqueeze(dim=-1), y_vec_right.unsqueeze(dim=-1), z_vec_right.unsqueeze(dim=-1)],
                         dim=-1),
            visual_left, visual_right)
        return gaze_final, iris_xy_hat, iris_left_center_hat, iris_right_center_hat, gaze_origin_batch, \
            optical_left, optical_right, visual_left, visual_right

    def cal_loss(self, gaze_hat, gaze_gt, iris_xy_hat, iris_xy, dst_batch, rad_left_right_visual_axis):
        if self.args.loss_gaze_type == 'l1':
            loss_gaze = torch.mean(torch.abs(gaze_hat - gaze_gt)) #(bs,2)
        elif self.args.loss_gaze_type == 'l2':
            loss_gaze = torch.mean((gaze_hat - gaze_gt)**2)  # (bs,2)
        else:
            raise NotImplementedError

        if self.args.loss_iris_type == 'l1':
            loss_iris = torch.mean(torch.abs(iris_xy_hat[:,:,:2] - iris_xy)) #(bs,32)
        elif self.args.loss_iris_type == 'l2':
            loss_iris = torch.mean((iris_xy_hat[:,:,:2] - iris_xy)**2) #(bs,32)
        else:
            raise NotImplementedError

        if dst_batch.shape[0] > 0:
            loss_dst = torch.mean(torch.log(1 + dst_batch))
        else:
            loss_dst = 0.

        loss_gauss = self.gauss_loss(rad_left_right_visual_axis)

        # convert pitch yaw to  x,y,z
        pitch = gaze_gt[:,0]
        yaw = gaze_gt[:,1]
        z_cord,x_cord,y_cord = -torch.cos(pitch)*torch.cos(yaw), torch.cos(pitch)*torch.sin(yaw), -torch.sin(pitch)

        pitch_hat = gaze_hat[:,0]
        yaw_hat = gaze_hat[:,1]
        z_cord_hat,x_cord_hat,y_cord_hat = -torch.cos(pitch_hat)*torch.cos(yaw_hat), torch.cos(pitch_hat)*torch.sin(yaw_hat), -torch.sin(pitch_hat)

        mae_angle = torch.arccos(torch.cosine_similarity(torch.cat([x_cord.unsqueeze(dim=1), y_cord.unsqueeze(dim=1), z_cord.unsqueeze(dim=1)], dim=1),
                                torch.cat([x_cord_hat.unsqueeze(dim=1), y_cord_hat.unsqueeze(dim=1), z_cord_hat.unsqueeze(dim=1)], dim=1), dim=1))
        mae_angle = torch.mean(mae_angle) / torch.pi * 180

        return loss_gaze, loss_iris, loss_dst, loss_gauss, mae_angle

    def geometric_transform(self, geo_params):
        scale_l = geo_params[:, 0]
        scale_r = geo_params[:, 1]

        translate_l_xyz = geo_params[:, 2:5].unsqueeze(dim=1).repeat(1,8,1)
        translate_r_xyz = geo_params[:, 5:8].unsqueeze(dim=1).repeat(1,8,1)

        pitch_l, yaw_l, phi_l = geo_params[:,8], geo_params[:,9], geo_params[:,10]
        pitch_r, yaw_r, phi_r = geo_params[:, 11], geo_params[:, 12], geo_params[:, 13]

        # pitch: rot by x-axis
        # yaw:   rot by y-axis
        # phi:   rot by z-axis
        # 我们旋转矩阵采用顺时针为正

        R_l_y = torch.zeros([geo_params.shape[0],3,3]).type_as(geo_params).to(geo_params.device)
        R_l_y[:, 0, 0] = torch.cos(yaw_l)
        R_l_y[:, 0, 2] = -torch.sin(yaw_l)
        R_l_y[:, 1, 1] = 1.0
        R_l_y[:, 2, 0] = torch.sin(yaw_l)
        R_l_y[:, 2, 2] = torch.cos(yaw_l)

        R_l_x = torch.zeros([geo_params.shape[0],3,3]).type_as(geo_params).to(geo_params.device)
        R_l_x[:, 0, 0] = 1.0
        R_l_x[:, 1, 1] = torch.cos(pitch_l)
        R_l_x[:, 1, 2] = torch.sin(pitch_l)
        R_l_x[:, 2, 1] = -torch.sin(pitch_l)
        R_l_x[:, 2, 2] = torch.cos(pitch_l)

        R_l_z = torch.zeros([geo_params.shape[0],3,3]).type_as(geo_params).to(geo_params.device)
        R_l_z[:, 0, 0] = torch.cos(phi_l)
        R_l_z[:, 0, 1] = torch.sin(phi_l)
        R_l_z[:, 1, 0] = -torch.sin(phi_l)
        R_l_z[:, 1, 1] = torch.cos(phi_l)
        R_l_z[:, 2, 2] = 1.0

        R_r_y = torch.zeros([geo_params.shape[0], 3, 3]).type_as(geo_params).to(geo_params.device)
        R_r_y[:, 0, 0] = torch.cos(yaw_r)
        R_r_y[:, 0, 2] = -torch.sin(yaw_r)
        R_r_y[:, 1, 1] = 1.0
        R_r_y[:, 2, 0] = torch.sin(yaw_r)
        R_r_y[:, 2, 2] = torch.cos(yaw_r)

        R_r_x = torch.zeros([geo_params.shape[0], 3, 3]).type_as(geo_params).to(geo_params.device)
        R_r_x[:, 0, 0] = 1.0
        R_r_x[:, 1, 1] = torch.cos(pitch_r)
        R_r_x[:, 1, 2] = torch.sin(pitch_r)
        R_r_x[:, 2, 1] = -torch.sin(pitch_r)
        R_r_x[:, 2, 2] = torch.cos(pitch_r)

        R_r_z = torch.zeros([geo_params.shape[0], 3, 3]).type_as(geo_params).to(geo_params.device)
        R_r_z[:, 0, 0] = torch.cos(phi_r)
        R_r_z[:, 0, 1] = torch.sin(phi_r)
        R_r_z[:, 1, 0] = -torch.sin(phi_r)
        R_r_z[:, 1, 1] = torch.cos(phi_r)
        R_r_z[:, 2, 2] = 1.0

        iris_left_points = self.iris_left_points.unsqueeze(dim=0).repeat(geo_params.shape[0],1,1).type_as(geo_params).to(geo_params.device)
        iris_right_points = self.iris_right_points.unsqueeze(dim=0).repeat(geo_params.shape[0], 1, 1).type_as(geo_params).to(geo_params.device)

        iris_left_points_hat = iris_left_points * ((scale_l+1.0).unsqueeze(dim=1).unsqueeze(dim=2))
        iris_right_points_hat = iris_right_points * ((scale_r+1.0).unsqueeze(dim=1).unsqueeze(dim=2))

        iris_left_points_hat = torch.bmm(R_l_z,torch.bmm(R_l_x,torch.bmm(R_l_y, iris_left_points_hat.transpose(1,2)))).transpose(1,2)
        iris_right_points_hat = torch.bmm(R_r_z,torch.bmm(R_r_x,torch.bmm(R_r_y, iris_right_points_hat.transpose(1, 2)))).transpose(1, 2)

        iris_left_points_hat = iris_left_points_hat + translate_l_xyz
        iris_right_points_hat = iris_right_points_hat + translate_r_xyz
        iris_xy_hat = torch.concat([iris_right_points_hat,iris_left_points_hat],dim=1)

        iris_right_center_hat = iris_right_points_hat.mean(dim=1)
        iris_left_center_hat = iris_left_points_hat.mean(dim=1)

        return iris_xy_hat,iris_right_center_hat,iris_left_center_hat

    def compute_intersection_batch(self, p1_batch, d1_batch, p2_batch, d2_batch, gaze_left, gaze_right):
        # p1_batch = p1_batch.to(torch.float64)
        # d1_batch = d1_batch.to(torch.float64)
        # p2_batch = p2_batch.to(torch.float64)
        # d2_batch = d2_batch.to(torch.float64)
        # gaze_left = gaze_left.to(torch.float64)
        # gaze_right = gaze_right.to(torch.float64)

        rad_left_right_visual_axis = self.batch_angle_between_vectors(d1_batch,d2_batch)

        # epsilon = 1e-10
        epsilon = 1e-6

        gaze_final = 0.5 * (gaze_left + gaze_right)

        A_batch = torch.concat([torch.sum(d1_batch * d1_batch, dim=-1, keepdim=True), -torch.sum(d1_batch * d2_batch, dim=-1, keepdim=True),
                                torch.sum(d1_batch * d2_batch, dim=-1, keepdim=True), -torch.sum(d2_batch * d2_batch, dim=-1, keepdim=True)],dim=-1).contiguous().view(-1,2,2)

        B_batch = torch.concat([torch.sum((p2_batch - p1_batch) * d1_batch, dim=-1, keepdim=True), torch.sum((p2_batch - p1_batch) * d2_batch, dim=-1, keepdim=True)],dim=-1).contiguous().view(-1,2,1)

        determinants_batch = torch.linalg.det(A_batch.cpu())
        determinants_batch = determinants_batch.to(p1_batch.device)

        is_invertible_mask = torch.abs(determinants_batch) > epsilon

        A_batch = A_batch[is_invertible_mask, :, :]
        B_batch = B_batch[is_invertible_mask, :, :]

        p1_batch = p1_batch[is_invertible_mask, :]
        d1_batch = d1_batch[is_invertible_mask, :]
        p2_batch = p2_batch[is_invertible_mask, :]
        d2_batch = d2_batch[is_invertible_mask, :]

        x_batch = (torch.linalg.inv(A_batch) @ B_batch).squeeze(dim=-1)
        t_batch = x_batch[:, 0].unsqueeze(dim=-1)
        s_batch = x_batch[:, 1].unsqueeze(dim=-1)

        q1_batch = p1_batch + t_batch * d1_batch
        q2_batch = p2_batch + s_batch * d2_batch

        # q1_q2 = q2_batch - q1_batch
        # q1_q2 = q1_q2 / torch.norm(q1_q2,p=2,dim=-1,keepdim=True)
        # is_vertical_check_1 = torch.sum(q1_q2 * d1_batch,dim=-1)
        # is_vertical_check_2 = torch.sum(q1_q2 * d2_batch, dim=-1)

        gaze_origin_batch = 0.5 * (p1_batch + p2_batch)  # center of both eyes
        gaze_target_batch = 0.5 * (q1_batch + q2_batch)
        dst_batch = torch.norm((q1_batch-q2_batch),p=2,dim=-1)

        assert gaze_origin_batch.size(0) == gaze_target_batch.size(0)

        gaze_analytical = gaze_target_batch - gaze_origin_batch

        pitch_analytical = torch.arcsin(torch.clamp(-gaze_analytical[:,1] / torch.norm(gaze_analytical,p=2,dim=-1), -0.99999, 0.99999))
        yaw_analytical = torch.zeros((pitch_analytical.size(0)), dtype=pitch_analytical.dtype).to(pitch_analytical.device)

        # if (-z)>0 then yaw = arctan(x/(-z))
        yaw_quadrant_mask_1 = (-gaze_analytical[:, 2]) > epsilon
        yaw_analytical[yaw_quadrant_mask_1] = torch.arctan(-gaze_analytical[:, 0][yaw_quadrant_mask_1] / gaze_analytical[:, 2][yaw_quadrant_mask_1])

        # if (-z)<0 and x>0 then yaw = arctan(x/(-z)) + pi
        yaw_quadrant_mask_2 = ((-gaze_analytical[:, 2]) < -epsilon) & (gaze_analytical[:, 0] > epsilon)
        yaw_analytical[yaw_quadrant_mask_2] = torch.arctan(-gaze_analytical[:, 0][yaw_quadrant_mask_2] / gaze_analytical[:, 2][yaw_quadrant_mask_2]) + torch.pi
        # if sum(yaw_quadrant_mask_2) > 0:
        #     print('yaw_quadrant_mask_2: ',sum(yaw_quadrant_mask_2))

        # if (-z)<0 and x<0 then yaw = arctan(x/(-z)) + pi
        yaw_quadrant_mask_3 = ((-gaze_analytical[:, 2]) < -epsilon) & (gaze_analytical[:, 0] < -epsilon)
        yaw_analytical[yaw_quadrant_mask_3] = torch.arctan(-gaze_analytical[:, 0][yaw_quadrant_mask_3] / gaze_analytical[:, 2][yaw_quadrant_mask_3])  - torch.pi
        # if sum(yaw_quadrant_mask_3) > 0:
        #     print('yaw_quadrant_mask_3: ',sum(yaw_quadrant_mask_3))

        # if (-z)==0 and x>0 then yaw = pi/2
        yaw_quadrant_mask_4 = (torch.abs(-gaze_analytical[:, 2]) < epsilon) & (gaze_analytical[:, 0] > epsilon)
        yaw_analytical[yaw_quadrant_mask_4] = 0.5 * torch.pi
        # if sum(yaw_quadrant_mask_4) > 0:
        #     print('yaw_quadrant_mask_4: ',sum(yaw_quadrant_mask_4))

        # if (-z)==0 and x<0 then yaw = -pi/2
        yaw_quadrant_mask_5 = (torch.abs(-gaze_analytical[:, 2]) < epsilon) & (gaze_analytical[:, 0] < -epsilon)
        yaw_analytical[yaw_quadrant_mask_5] = - 0.5 * torch.pi
        # if sum(yaw_quadrant_mask_5) > 0:
        #     print('yaw_quadrant_mask_5: ',sum(yaw_quadrant_mask_5))

        # if (-z)==0 and x==0 then yaw = 0
        yaw_quadrant_mask_6 = (torch.abs(-gaze_analytical[:, 2]) < epsilon) & (torch.abs(gaze_analytical[:, 0]) < epsilon)
        yaw_analytical[yaw_quadrant_mask_6] = 0.0
        # if sum(yaw_quadrant_mask_6) > 0:
        #     print('yaw_quadrant_mask_6: ',sum(yaw_quadrant_mask_6))

        yaw_quadrant_mask = torch.stack([yaw_quadrant_mask_1, yaw_quadrant_mask_2, yaw_quadrant_mask_3, yaw_quadrant_mask_4, yaw_quadrant_mask_5, yaw_quadrant_mask_6])
        yaw_quadrant_mask = yaw_quadrant_mask.sum(dim=0)
        assert (yaw_quadrant_mask<=1).all()

        gaze_final[is_invertible_mask] = torch.concat([pitch_analytical.unsqueeze(dim=-1),yaw_analytical.unsqueeze(dim=-1)],dim=-1)

        return gaze_final, gaze_origin_batch, gaze_target_batch, dst_batch, rad_left_right_visual_axis

    def batch_angle_between_vectors(self, u, v, eps=1e-6):
        # 计算点积
        dot_product = torch.sum(u * v, dim=1)

        # 计算模长
        u_norm = torch.norm(u, dim=1)
        v_norm = torch.norm(v, dim=1)

        # 计算 cos(theta)，并使用 eps 避免除以零
        cos_theta = dot_product / (u_norm * v_norm + eps)

        # 将 cos(theta) 的值截取到 [-1, 1]，以避免数值误差超出 arccos 的定义域
        cos_theta = torch.clamp(cos_theta, -1.0, 1.0)

        # 计算角度 (弧度)
        theta = torch.acos(cos_theta)

        return theta

    def configure_optimizers(self):
        #return torch.optim.Adam(self.parameters(), lr=0.0002)
        # opt = torch.optim.SGD(self.parameters(), lr = 0.1, momentum=0.9, weight_decay = 0.0005)
        if self.args.optimizer == 'Adam':
            opt = torch.optim.Adam(self.parameters(), lr=self.args.lr)
        elif self.args.optimizer == 'SGD':
            opt = torch.optim.SGD(self.parameters(), lr=self.args.lr, momentum=self.args.momentum, weight_decay=self.args.weight_decay)
        else:
            raise NotImplemented

        if self.args.lr_scheduler == 'StepLR':
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer=opt, step_size=self.args.lr_step_size, gamma=self.args.lr_step_gama)
        elif self.args.lr_scheduler == 'MultiStepLR':
            scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer=opt, milestones=self.args.lr_multistep_milestones, gamma=self.args.lr_multistep_gama)
        elif self.args.lr_scheduler == 'ExponentialLR':
            scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer=opt, gamma=self.args.lr_exponential_gama)
        else:
            raise NotImplemented

        lr_scheduler = {
                'scheduler': scheduler,
                'name': 'learning_rate',
                'interval':'epoch',
                'frequency': 1}
        return [opt], [lr_scheduler]

class GaussianLoss(nn.Module):
    def __init__(self, mu_learnable, sigma_learnable, mu=0., sigma=0.):
        super(GaussianLoss, self).__init__()
        # 定义可学习的均值和对数标准差
        if mu_learnable:
            # self.mu = nn.Parameter(torch.abs(torch.randn(1)),requires_grad=True)  # 可学习的均值
            self.mu = nn.Parameter(torch.tensor(mu/180.*torch.pi), requires_grad=True)
        else:
            self.mu = nn.Parameter(torch.tensor(mu/180.*torch.pi), requires_grad=False)

        if sigma_learnable:
            # self.log_sigma = nn.Parameter(torch.log(torch.abs(torch.randn(1))),requires_grad=True)  # 对数标准差
            assert sigma > 0
            self.log_sigma = nn.Parameter(torch.log(torch.tensor(sigma/180.*torch.pi)), requires_grad=True)
        else:
            assert sigma > 0
            self.log_sigma = nn.Parameter(torch.log(torch.tensor(sigma/180.*torch.pi)), requires_grad=False)

    def forward(self, x):
        # 将对数标准差转换为标准差
        sigma = torch.exp(self.log_sigma)
        dist = Normal(self.mu, sigma)
        log_likelihood = torch.clamp(dist.log_prob(x),max=-1e-6)
        nie = -log_likelihood.mean()
        if nie < 0:
            nie1 = 1
        return -log_likelihood.mean()

if __name__ == '__main__':
    import cv2
    import numpy as np

    res_eyes_path = 'assets/eyes3d.pkl'
    eye_mean = mio.import_pickle(res_eyes_path)
    iris_idx_481 = eye_mean['mask481']['idxs_iris']

    iris_left_points = torch.tensor(eye_mean['right_points'][iris_idx_481])[:,[1,0,2]]
    iris_left_points[:,2] = 0

    geo_params = torch.tensor([0.0,1.0,0.0]).unsqueeze(dim=0)

    pitch_l, yaw_l, phi_l = geo_params[:,0], geo_params[:,1], geo_params[:,2]

    R_l_y = torch.zeros([geo_params.shape[0], 3, 3]).type_as(geo_params).to(geo_params.device)
    R_l_y[:, 0, 0] = torch.cos(yaw_l)
    R_l_y[:, 0, 2] = -torch.sin(yaw_l)
    R_l_y[:, 1, 1] = 1.0
    R_l_y[:, 2, 0] = torch.sin(yaw_l)
    R_l_y[:, 2, 2] = torch.cos(yaw_l)

    R_l_x = torch.zeros([geo_params.shape[0], 3, 3]).type_as(geo_params).to(geo_params.device)
    R_l_x[:, 0, 0] = 1.0
    R_l_x[:, 1, 1] = torch.cos(pitch_l)
    R_l_x[:, 1, 2] = torch.sin(pitch_l)
    R_l_x[:, 2, 1] = -torch.sin(pitch_l)
    R_l_x[:, 2, 2] = torch.cos(pitch_l)

    R_l_z = torch.zeros([geo_params.shape[0], 3, 3]).type_as(geo_params).to(geo_params.device)
    R_l_z[:, 0, 0] = torch.cos(phi_l)
    R_l_z[:, 0, 1] = torch.sin(phi_l)
    R_l_z[:, 1, 0] = -torch.sin(phi_l)
    R_l_z[:, 1, 1] = torch.cos(phi_l)
    R_l_z[:, 2, 2] = 1.0

    iris_left_points = iris_left_points.unsqueeze(dim=0).repeat(geo_params.shape[0], 1, 1).type_as(geo_params).to(geo_params.device)
    iris_left_points_hat = torch.bmm(R_l_z, torch.bmm(R_l_x, torch.bmm(R_l_y, iris_left_points.transpose(1,2)))).transpose(1, 2)

    iris_left_points = iris_left_points.squeeze(dim=0).cpu().numpy()*150.0 + 200.0
    iris_left_points_hat = iris_left_points_hat.squeeze(dim=0).cpu().numpy()*150.0 + 200.0

    canvas_right = np.zeros((500,500,3),dtype=np.int8)
    for i in range(8):
        cv2.circle(canvas_right,(int(iris_left_points[i,0]),int(iris_left_points[i,1])),5,(0,0,255))
        cv2.putText(canvas_right,str(i),(int(iris_left_points[i,0]),int(iris_left_points[i,1])),cv2.FONT_HERSHEY_PLAIN,1,(0,0,255),1)

        cv2.circle(canvas_right,(int(iris_left_points_hat[i,0]),int(iris_left_points_hat[i,1])),5,(0,255,0))
        cv2.putText(canvas_right,str(i),(int(iris_left_points_hat[i,0]),int(iris_left_points_hat[i,1])),cv2.FONT_HERSHEY_PLAIN,1,(0,255,0),1)
    cv2.imshow('canvas_right',canvas_right)
    cv2.waitKey(10)
    p = 1