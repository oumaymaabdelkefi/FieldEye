"""HybridSeg model definition, copied verbatim from CS495_Hybrid_CNN_Transformer_FieldEye.ipynb
(section 3) so that outputs/hybrid_best.pt loads with load_state_dict. Keep in sync with the notebook."""
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

# constants from the notebook's data-pipeline cell
CLASS_NAMES = ["soil", "crop", "weed"]
PALETTE = np.array([[110, 80, 50], [40, 170, 60], [220, 40, 40]], dtype=np.uint8)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class ConvBNReLU(nn.Sequential):
    def __init__(self, i, o, k=3, s=1):
        super().__init__(nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

class ResBlock(nn.Module):
    def __init__(self, i, o, stride=1):
        super().__init__()
        self.c1 = ConvBNReLU(i, o, 3, stride)
        self.c2 = nn.Sequential(nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o))
        self.skip = nn.Identity() if (i == o and stride == 1) else nn.Sequential(
            nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))
        self.act = nn.ReLU(inplace=True)
    def forward(self, x): return self.act(self.c2(self.c1(x)) + self.skip(x))

class TransformerBlock(nn.Module):
    def __init__(self, d, heads, mlp_ratio=4, drop=0.0):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp_ratio * d), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(mlp_ratio * d, d), nn.Dropout(drop))
    def forward(self, x, return_attn=False):
        B, N, D = x.shape
        qkv = self.qkv(self.n1(x)).reshape(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if return_attn:   # explicit attention, only used for visualization
            attn = ((q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)).softmax(-1)
            o = attn @ v
        else:
            attn = None
            o = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(o.transpose(1, 2).reshape(B, N, D))
        x = x + self.mlp(self.n2(x))
        return x, attn

class UpBlock(nn.Module):
    def __init__(self, i, skip, o):
        super().__init__()
        self.up = nn.ConvTranspose2d(i, o, 2, stride=2)
        self.conv = nn.Sequential(ConvBNReLU(o + skip, o), ConvBNReLU(o, o))
    def forward(self, x, s): return self.conv(torch.cat([self.up(x), s], 1))

class HybridSeg(nn.Module):
    def __init__(self, n_classes=3, dim=384, depth=6, heads=6, use_transformer=True, pos_grid=32):
        super().__init__()
        self.use_transformer = use_transformer
        self.stem = nn.Sequential(ConvBNReLU(3, 32), ConvBNReLU(32, 32))                                  # 1/1, 32
        self.s1 = nn.Sequential(ResBlock(32, 64, 2), ResBlock(64, 64))                                    # 1/2, 64
        self.s2 = nn.Sequential(ResBlock(64, 128, 2), ResBlock(128, 128))                                 # 1/4, 128
        self.s3 = nn.Sequential(ResBlock(128, 256, 2), ResBlock(256, 256))                                # 1/8, 256
        self.s4 = nn.Sequential(ResBlock(256, dim, 2), ResBlock(dim, dim))                                # 1/16, dim
        if use_transformer:
            self.pos = nn.Parameter(torch.zeros(1, dim, pos_grid, pos_grid)); nn.init.trunc_normal_(self.pos, std=0.02)
            self.blocks = nn.ModuleList([TransformerBlock(dim, heads) for _ in range(depth)])
            self.norm = nn.LayerNorm(dim)
        self.d4 = UpBlock(dim, 256, 256)
        self.d3 = UpBlock(256, 128, 128)
        self.d2 = UpBlock(128, 64, 64)
        self.d1 = UpBlock(64, 32, 32)
        self.head = nn.Conv2d(32, n_classes, 1)

    def bottleneck(self, f, return_attn=False):
        if not self.use_transformer: return f, None
        B, C, H, W = f.shape
        pos = F.interpolate(self.pos, size=(H, W), mode="bicubic", align_corners=False) if self.pos.shape[-2:] != (H, W) else self.pos
        t = (f + pos).flatten(2).transpose(1, 2)                       # B, N, C
        attn = None
        for i, blk in enumerate(self.blocks):
            t, a = blk(t, return_attn=(return_attn and i == len(self.blocks) - 1))
            if a is not None: attn = a
        t = self.norm(t).transpose(1, 2).reshape(B, C, H, W)
        return t, attn

    def forward(self, x, return_attn=False):
        s0 = self.stem(x); s1 = self.s1(s0); s2 = self.s2(s1); s3 = self.s3(s2); f = self.s4(s3)
        t, attn = self.bottleneck(f, return_attn)
        y = self.d1(self.d2(self.d3(self.d4(t, s3), s2), s1), s0)
        out = self.head(y)
        return (out, attn) if return_attn else out
