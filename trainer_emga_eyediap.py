from argparse import ArgumentParser

import os
import os.path as osp
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.callbacks import LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
import timm
from datasets.dataset_eyediap_base import GazeDataset_eyediap_base
import time

import warnings
warnings.filterwarnings('ignore')

os.environ["CUDA_VISIBLE_DEVICES"] = '0'

def cli_main():
    pl.seed_everything(727)
    parser = ArgumentParser()
    parser.add_argument('--method', default='EMGA', type=str,help='EMGA')
    parser.add_argument('--backbone', default='resnet18d', type=str,help='resnet18d,resnet50d,vgg16_bn,efficientnet_b0,')
    parser.add_argument('--idx_start', default=0, type=int)
    parser.add_argument('--idx_end', default=4, type=int)
    parser.add_argument('--noise_type', default=False, type=bool)
    parser.add_argument('--rotate_limit', default=20.0, type=float)

    parser.add_argument('--is_loss_gaze', default=True, type=bool, help='')
    parser.add_argument('--is_loss_iris', default=True, type=bool, help='')
    parser.add_argument('--is_loss_dst', default=True, type=bool, help='')
    parser.add_argument('--is_loss_gauss', default=True, type=bool, help='')

    parser.add_argument('--is_gauss_mu_learnable', default=True, type=bool, help='')
    parser.add_argument('--is_gauss_sigma_learnable', default=True, type=bool, help='')
    parser.add_argument('--gauss_mu', default=10.0, type=float, help='')
    parser.add_argument('--gauss_sigma', default=5.0, type=float, help='')

    parser.add_argument('--loss_gaze_type', default='l1', type=str, help='l1,l2')
    parser.add_argument('--loss_iris_type', default='l1', type=str, help='l1,l2')
    parser.add_argument('--batch_size', default=64, type=int)
    parser.add_argument('--lr', default=1e-3, type=float, help='2e-4 for Adam')

    parser.add_argument('--epoch', default=100, type=int)
    parser.add_argument('--lr_multistep_milestones', default=[70,90], type=list,help='only for MultiStepLR')
    parser.add_argument('--dropout', default=0.0, type=float, help='dropout rate')

    parser.add_argument('--pretrain', default=True, type=bool, help='pretrained weight for backbone')
    parser.add_argument('--pretrain_dataset', default='ImageNet-1k', type=str, help='pretrained dataset')
    parser.add_argument('--pretrain_filepath', default=
    {
        'ImageNet-1k':
                        {'efficientnet_b0':       '/share/share/niewei/pretrained_weights/gaze/efficientnet_b0_ra-3dd342df.pth',
                         'resnet18d':             '/share/share/niewei/pretrained_weights/gaze/resnet18d_ra2-48a79e06.pth',
                         'resnet50d':             '/share/share/niewei/pretrained_weights/gaze/resnet50d_ra2-464e36ba.pth',
                         'vgg16_bn':              '/share/share/niewei/pretrained_weights/gaze/vgg16_bn-6c64b313.pth',
                         'vit_base_patch16_224':  '/share/share/niewei/pretrained_weights/gaze/B_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.0-sd_0.0--imagenet2012-steps_20k-lr_0.01-res_224.pt'},
        'ETHX-Gaze':
            {
                # 'resnet18d':'/share/share/niewei/code/igtg-gaze-kappa/work_dirs/EyeDiap/IGTG-Asym/resnet18d/ImageNet-1k/gaze_20.0_iris_20.0_focus_0.0_dst_0.0_bs_64_lr_0.0002_drop_0.0/00/2024-10-01_01-07-47/epoch=16-val_mae_angle=5.879507.ckpt'
                'resnet18d': '/share/share/niewei/code/igtg-gaze-plus/work_dirs/EyeDiap/IGTG-Plus-v3_3/resnet18d/ImageNet-1k/bs_64_lr_0.001_drop_0.0/00/2024-10-11_22-06-53/epoch=59-val_mae_angle=4.409630.ckpt'
            }
    },
                        type=dict, help='pretrained file paths')

    #########################################################################################################
    parser.add_argument('--dataset', default='EyeDiap', type=str)
    parser.add_argument('--root', default='/share/share/niewei/datasets/EyeDiap/Data', type=str)
    parser.add_argument('--num-gpus', default=1, type=int)
    #########################################################################################################

    parser.add_argument('--loss', default='L1Loss', type=str, help='MSELoss, L1Loss, SmoothL1Loss')

    parser.add_argument('--optimizer', default='Adam', type=str, help='Adam or SGD')

    parser.add_argument('--momentum', default=0.9, type=float,help='only for SGD')
    parser.add_argument('--weight_decay', default=1e-4, type=float,help='only for SGD')
    parser.add_argument('--lr_scheduler', default='MultiStepLR', type=str, help='StepLR, MultiStepLR, ExponentialLR')
    ############################################################################################################
    parser.add_argument('--lr_step_size', default=10, type=int,help='only for StepLR')
    parser.add_argument('--lr_step_gama', default=0.1, type=float,help='only for StepLR')
    ############################################################################################################
    parser.add_argument('--lr_multistep_gama', default=0.1, type=float,help='only for MultiStepLR')
    ############################################################################################################
    parser.add_argument('--lr_exponential_gama', default=0.9, type=float,help='only for ExponentialLR')
    ############################################################################################################

    parser.add_argument('--tf32', action='store_true')
    parser = pl.Trainer.add_argparse_args(parser)
    args = parser.parse_args()

    assert args.idx_end > args.idx_start
    if not args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    for i in range(args.idx_start, args.idx_end):
        # ------------
        # data
        # ------------
        train_set = GazeDataset_eyediap_base(root_dir=args.root, is_train=True, test_idx=i,args=args)
        val_set = GazeDataset_eyediap_base(root_dir=args.root, is_train=False, test_idx=i,args=args)
        print('train data size:', len(train_set))

        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=8, pin_memory=True)
        val_loader = DataLoader(val_set, batch_size=args.batch_size, num_workers=8, shuffle=False)

        args.augmentations = train_set.transform.transforms

        # ------------
        # model
        # ------------
        if args.method == 'EMGA':
            from models.EMGA import EMGA
            if args.pretrain and args.pretrain_dataset == 'ETHX-Gaze':
                model = EMGA.load_from_checkpoint(args.pretrain_filepath[args.pretrain_dataset][args.backbone],
                                                       backbone=args.backbone, epoch=args.epoch, args=args)
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        print(name, param.data)
            else:
                model = EMGA(backbone=args.backbone, epoch=args.epoch, args=args)
        else:
            raise NotImplemented

        abla_loss_component = 'loss-component_'+str(args.is_loss_gaze)+'_'+str(args.is_loss_iris)+'_'+str(args.is_loss_dst)+'_'+str(args.is_loss_gauss)
        abla_gaze_iris_loss_type = 'gaze-iris-loss-type_'+str(args.loss_gaze_type)+'_'+str(args.loss_iris_type)
        abla_gauss_learnable = 'gauss-loss-learnable_'+str(args.is_gauss_mu_learnable)+'_'+str(args.is_gauss_sigma_learnable)
        # if args.is_gauss_mu_learnable:
        #     args.gauss_mu = -1
        # if args.is_gauss_sigma_learnable:
        #     args.gauss_sigma = -1
        abla_gauss_mu_sigma = 'gauss-mu-sigma_'+str(args.gauss_mu)+'_'+str(args.gauss_sigma)

        hyper_params = 'bs_' + str(args.batch_size) + '_lr_' + str(args.lr) + '_drop_' + str(args.dropout)

        if args.pretrain:
            ckpt_path = os.path.join('work_dirs', args.dataset, args.method, args.backbone, args.pretrain_dataset,abla_loss_component,abla_gaze_iris_loss_type,abla_gauss_learnable,abla_gauss_mu_sigma,hyper_params,str(i).zfill(2),time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime()))
        else:
            ckpt_path = os.path.join('work_dirs', args.dataset, args.method, args.backbone, 'no_pretrain',abla_loss_component,abla_gaze_iris_loss_type,abla_gauss_learnable,abla_gauss_mu_sigma,hyper_params,str(i).zfill(2),time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime()))
        print(ckpt_path)
        if not os.path.exists(ckpt_path):
            os.makedirs(ckpt_path)

        # ------------
        # training
        # ------------
        checkpoint_callback = ModelCheckpoint(
                monitor='val_mae_angle',
                dirpath=ckpt_path,
                filename='{epoch:02d}-{val_mae_angle:.6f}',
                save_top_k=1,
                mode='min',
                )
        lr_monitor = LearningRateMonitor(logging_interval='step')
        trainer = pl.Trainer(
            gpus = args.num_gpus,
            accelerator="gpu",
            strategy="ddp",
            benchmark=True,
            logger=TensorBoardLogger(osp.join(ckpt_path, 'logs')),
            callbacks=[checkpoint_callback, lr_monitor],
            check_val_every_n_epoch=1,
            #progress_bar_refresh_rate=1,
            max_epochs=args.epoch,
            num_sanity_val_steps=2
        )
        trainer.fit(model, train_loader, val_loader)

if __name__ == '__main__':
    cli_main()

