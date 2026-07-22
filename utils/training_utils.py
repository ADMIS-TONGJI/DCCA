import torch
import numpy as np

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def unwrap_model(model):
    if hasattr(model, 'module'):
        return model.module
    else:
        return model


class Cacher():
    def __init__(self, n_sample, n_dim, cache_file) -> None:
        self.feature = torch.zeros(size=(n_sample, n_dim))
        self.cache_file = cache_file

    def load_batch(self, index, features):
        self.feature[index] = features.detach().cpu()

    def save(self):
        np.save(self.cache_file, self.feature)


def debug_print(myargs, *args, **kwargs):
    if myargs.testing:
        print(*args, **kwargs)


def debug_exit(myargs):
    if myargs.testing:
        exit(0)

import matplotlib.pyplot as plt
import seaborn as sns



def debug_draw_attention_mask(myargs, attention_mask, output_name='attention_mask.png'): 
    if not myargs.testing:
        return
    
    h, w = attention_mask.shape

    # 绘制热力图
    plt.figure(figsize=(10, 10))
    plt.imshow(attention_mask.cpu().numpy(), cmap='hot', interpolation='nearest')
    plt.xticks(np.arange(w), np.arange(w), ha='right', fontsize=4) # , rotation=45
    plt.yticks(np.arange(h), np.arange(h), fontsize=4)
    # 标题
    # plt.title(f'RSITMD w/ obj class ratio per category (LSKNet threshold={threshold})')
    # plt.grid(color='white', linewidth=1)

    # 设置网格在方块之间
    plt.gca().set_xticks(np.arange(-0.5, w, 1), minor=True)
    plt.gca().set_yticks(np.arange(-0.5, h, 1), minor=True)
    plt.gca().grid(which="minor", color='white', linestyle='-', linewidth=2)
    plt.gca().tick_params(which="minor", size=0)  # 隐藏小刻度
    plt.colorbar(orientation='horizontal')

    plt.savefig(f'{output_name}')