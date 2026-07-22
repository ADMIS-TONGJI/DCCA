import torch
from .CLIP import CLIPLoss, GNPELoss


AVALIABLE_LOSS_FUNCTIONS = ['InfoNCE','GNPELoss']
NEED_LOGIT_SCALE = ['InfoNCE', 'GNPELoss']
NEED_GATHER = ['InfoNCE', ]


def get_loss(args):
    if args.loss=='InfoNCE':
        return CLIPLoss
    elif args.loss == 'GNPELoss':
        return GNPELoss