import torch
from torch.nn import functional as F


def counting_loss(out, gt, offset_weight=1., density_weight=1., count_weight=.1, empty_divisor=256.):
    # Float32 reductions avoid FP16 overflow in dense maps.
    logits = out['heatmap'].float()
    p = logits.sigmoid()
    y = gt['heatmap'].float()
    valid = gt['valid']
    pos = (y == 1).float()
    neg = (y < 1).float()
    positive = -F.logsigmoid(logits) * (1 - p).square() * pos
    negative = -F.logsigmoid(-logits) * p.square() * (1 - y).pow(4) * neg
    n = pos.sum((1, 2, 3))
    # Empty scenes otherwise dominate due to thousands of background cells.
    n = torch.where(n > 0, n, (valid.sum((1, 2, 3)) / empty_divisor).clamp_min(1))
    hm = (((positive + negative) * valid).sum((1, 2, 3)) / n).mean()
    off = (F.smooth_l1_loss(out['offset'].float(), gt['offset'], reduction='none') * gt['mask']).sum() / gt['mask'].sum().clamp_min(1)
    total = hm + offset_weight * off
    info = {'heatmap': hm.detach(), 'offset': off.detach()}
    if 'density' in out:
        d = out['density'].float() * valid
        target = gt['density']
        dims = (1, 2, 3)
        count = target.sum(dims)
        dl = ((d - target).abs().sum(dims) / (count + 1)).mean()
        cl = ((d.sum(dims) - count).abs() / (count + 1)).mean()
        total = total + density_weight * dl + count_weight * cl
        info.update(density=dl.detach(), count=cl.detach())
    return total, info
