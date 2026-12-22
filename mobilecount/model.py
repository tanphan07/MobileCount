import math
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights

MOBILENET_V4_MODELS = {
    'mobilenet_v4_conv_medium': 'mobilenetv4_conv_medium.e500_r256_in1k',
    'mobilenet_v4_conv_large': 'mobilenetv4_conv_large.e500_r256_in1k',
}

CONVNEXT_MODELS = {
    'convnext_tiny_dinov3': 'convnext_tiny.dinov3_lvd1689m',
}


def make_norm(c, kind='bn'):
    if kind == 'group':
        return nn.GroupNorm(math.gcd(8, c), c)
    return nn.BatchNorm2d(c)


def conv(a, b, k=1, groups=1, norm='bn'):
    act = nn.GELU() if norm == 'group' else nn.ReLU(inplace=True)
    return nn.Sequential(
        nn.Conv2d(a, b, k, padding=k // 2, groups=groups, bias=False),
        make_norm(b, norm),
        act,
    )


def refine(c, norm='bn'):
    return nn.Sequential(conv(c, c, 3, groups=c, norm=norm), conv(c, c, norm=norm))


class CrossAttn2d(nn.Module):
    """Lightweight multi-head cross-attention from image feature map (Q) to exemplar spatial tokens (K, V)."""

    def __init__(self, c, heads=4, norm='group'):
        super().__init__()
        self.heads = heads
        self.scale = (c // heads) ** -0.5
        self.q = nn.Conv2d(c, c, 1, bias=False)
        self.kv = nn.Conv2d(c, c * 2, 1, bias=False)
        self.proj = nn.Conv2d(c, c, 1, bias=False)
        self.norm = make_norm(c, norm)

    def forward(self, x, proto):
        b, c, h, w = x.shape
        d = c // self.heads
        q = self.q(x).reshape(b, self.heads, d, h * w).transpose(-1, -2)  # B, H, HW, d
        kv = self.kv(proto).reshape(b, 2, self.heads, d, -1)
        k, v = kv[:, 0], kv[:, 1]  # B, H, d, M
        attn = torch.matmul(q, k) * self.scale  # B, H, HW, M
        attn = attn.softmax(dim=-1)
        out = torch.matmul(attn, v.transpose(-1, -2))  # B, H, HW, d
        out = out.transpose(-1, -2).reshape(b, c, h, w)
        return self.norm(x + self.proj(out))


class SelfAttn2d(nn.Module):
    """Global self-attention on the coarsest feature map (e.g., P5 20x20 = 400 tokens)."""

    def __init__(self, c, heads=4, norm='group'):
        super().__init__()
        self.heads = heads
        self.scale = (c // heads) ** -0.5
        self.qkv = nn.Conv2d(c, c * 3, 1, bias=False)
        self.proj = nn.Conv2d(c, c, 1, bias=False)
        self.norm = make_norm(c, norm)

    def forward(self, x):
        b, c, h, w = x.shape
        d = c // self.heads
        qkv = self.qkv(x).reshape(b, 3, self.heads, d, h * w)
        q, k, v = qkv[:, 0].transpose(-1, -2), qkv[:, 1], qkv[:, 2].transpose(-1, -2)
        attn = (torch.matmul(q, k) * self.scale).softmax(dim=-1)
        out = torch.matmul(attn, v).transpose(-1, -2).reshape(b, c, h, w)
        return self.norm(x + self.proj(out))


class MobileCount(nn.Module):
    """Static RGB inputs, fixed stride 4. Shared backbone, cached per-level prototypes."""
    stride = 4

    def __init__(
        self, channels=64, pretrained=False, density=False, matching='full',
        backbone='mobilenet_v3_large', feature_norm='shared', verify=False,
    ):
        super().__init__()
        if matching not in ('full', 'mul', 'cross_attn'):
            raise ValueError(f'invalid matching mode: {matching}')
        if feature_norm not in ('shared', 'frozen_backbone', 'group'):
            raise ValueError(f'invalid feature_norm: {feature_norm}')
        self.channels, self.density, self.matching = channels, density, matching
        self.backbone_name = backbone
        self.feature_norm = feature_norm
        self.verify = verify
        norm_kind = 'group' if feature_norm == 'group' else 'bn'

        if backbone == 'mobilenet_v3_large':
            weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            self.backbone = mobilenet_v3_large(weights=weights).features[:13]
            feature_channels = (24, 40, 112)
        elif backbone in MOBILENET_V4_MODELS:
            import timm

            pyramid = timm.create_model(
                MOBILENET_V4_MODELS[backbone], pretrained=pretrained, features_only=True,
                out_indices=(1, 2, 3),
            )
            last_stage = pyramid.feature_info.get_dicts()[-1]['stage']
            pyramid.blocks = pyramid.blocks[:last_stage]
            self.backbone = pyramid
            feature_channels = pyramid.feature_info.channels()
        elif backbone in CONVNEXT_MODELS:
            import timm

            pyramid = timm.create_model(
                CONVNEXT_MODELS[backbone], pretrained=pretrained, features_only=True,
                out_indices=(0, 1, 2, 3),
            )
            self.backbone = pyramid
            feature_channels = pyramid.feature_info.channels()
        else:
            raise ValueError(f'unknown backbone: {backbone}')

        self.num_levels = len(feature_channels)
        self.projections = nn.ModuleList(conv(c, channels, norm=norm_kind) for c in feature_channels)
        if feature_norm == 'frozen_backbone':
            self.exemplar_norms = nn.ModuleList(nn.BatchNorm2d(channels) for _ in feature_channels)

        if matching == 'cross_attn':
            # Spatial 3x3 cross-attention on P3..P_last + cosine similarity channel.
            self.cross_attn = nn.ModuleList(
                CrossAttn2d(channels, heads=4, norm=norm_kind) for _ in range(self.num_levels - 1)
            )
            self.global_ctx = SelfAttn2d(channels, heads=4, norm=norm_kind)
            in_ch = 3 * channels + 1
        else:
            in_ch = (3 if matching == 'full' else 2) * channels

        self.fusion = nn.ModuleList([
            nn.Sequential(conv(in_ch, channels, norm=norm_kind), refine(channels, norm=norm_kind))
            for _ in range(self.num_levels)
        ])
        if self.num_levels == 3:
            # Keep exact attribute names (p3, p2) for backward compatibility with V1-V3 checkpoints.
            self.p3 = refine(channels, norm=norm_kind)
            self.p2 = refine(channels, norm=norm_kind)
        else:
            self.fpn = nn.ModuleList(refine(channels, norm=norm_kind) for _ in range(self.num_levels - 1))

        self.head = refine(channels, norm=norm_kind)
        self.heatmap = nn.Conv2d(channels, 1, 1)
        self.offset = nn.Conv2d(channels, 2, 1)
        nn.init.constant_(self.heatmap.bias, -2.19)
        if verify:
            self.verify_img = nn.Conv2d(channels, channels, 1, bias=False)
            self.verify_ex = nn.Linear(channels * 2, channels, bias=False)
            self.verify_scale = nn.Parameter(torch.tensor(2.0))
            self.verify_bias = nn.Parameter(torch.tensor(0.0))
        if density:
            self.density_head = nn.Conv2d(channels, 1, 1)
            nn.init.constant_(self.density_head.bias, -6.)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        if mode and self.feature_norm == 'frozen_backbone':
            for layer in self.backbone.modules():
                if isinstance(layer, nn.BatchNorm2d):
                    layer.eval()
        return self

    def features(self, x, *, exemplar=False):
        if self.backbone_name == 'mobilenet_v3_large':
            maps = []
            for i, layer in enumerate(self.backbone):
                x = layer(x)
                if i in (3, 6, 12):
                    maps.append(x)
        else:
            maps = self.backbone(x)
        if exemplar and self.feature_norm == 'frozen_backbone':
            return [
                projection[2](norm(projection[0](feature)))
                for projection, norm, feature in zip(self.projections, self.exemplar_norms, maps)
            ]
        return [projection(feature) for projection, feature in zip(self.projections, maps)]

    def encode_exemplar(self, exemplar):
        feats = self.features(exemplar, exemplar=True)
        if self.matching == 'cross_attn':
            # P2: global 1x1; P3..P_last: spatial 3x3 tokens (bilinear resize is static & ONNX/CoreML-safe).
            out = [feats[0].mean(dim=(-2, -1), keepdim=True)]
            for f in feats[1:]:
                out.append(F.interpolate(f, size=(3, 3), mode='bilinear', align_corners=False))
            return tuple(out)
        return tuple(F.adaptive_avg_pool2d(x, 1) for x in feats)

    def count(self, image, prototypes, include_density=True):
        feats = self.features(image)
        fused = []
        for i, (x, p, layer) in enumerate(zip(feats, prototypes, self.fusion)):
            p_global = p.mean(dim=(-2, -1), keepdim=True)
            if self.matching == 'cross_attn':
                x_ctx = self.cross_attn[i - 1](x, p) if i > 0 else x
                cos = (F.normalize(x, dim=1, eps=1e-6) * F.normalize(p_global, dim=1, eps=1e-6)).sum(dim=1, keepdim=True)
                fused.append(layer(torch.cat([x_ctx, x * p_global, torch.abs(x - p_global), cos], dim=1)))
            else:
                parts = [x, x * p_global]
                if self.matching == 'full':
                    parts.append(torch.abs(x - p_global))
                fused.append(layer(torch.cat(parts, dim=1)))

        if self.matching == 'cross_attn':
            fused[-1] = self.global_ctx(fused[-1])

        if self.num_levels == 3:
            a, b, c = fused
            b = self.p3(b + F.interpolate(c, size=b.shape[-2:], mode='nearest'))
            a = self.p2(a + F.interpolate(b, size=a.shape[-2:], mode='nearest'))
        else:
            cur = fused[-1]
            for i in range(self.num_levels - 2, -1, -1):
                cur = self.fpn[i](fused[i] + F.interpolate(cur, size=fused[i].shape[-2:], mode='bilinear', align_corners=False))
            a = cur

        z = self.head(a)
        hm = self.heatmap(z)
        if self.verify:
            p_hi = torch.cat([
                prototypes[-2].mean(dim=(-2, -1)),
                prototypes[-1].mean(dim=(-2, -1)),
            ], dim=1)
            v_ex = self.verify_ex(p_hi).unsqueeze(-1).unsqueeze(-1)
            v_img = self.verify_img(z)
            sim = (F.normalize(v_img, dim=1, eps=1e-6) * F.normalize(v_ex, dim=1, eps=1e-6)).sum(dim=1, keepdim=True)
            hm = hm + self.verify_scale * sim + self.verify_bias

        out = {'heatmap': hm, 'offset': self.offset(z)}
        if self.density and include_density:
            out['density'] = F.softplus(self.density_head(z))
        return out

    def forward(self, image, exemplar):
        return self.count(image, self.encode_exemplar(exemplar))

    def freeze_bn(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
