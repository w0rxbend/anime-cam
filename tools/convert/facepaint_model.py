"""AnimeGANv2 generator (bryandlee/animegan2-pytorch model.py, MIT) re-typed so that
state-dict keys are identical to upstream. Differences from upstream are export-only:
  * ReflectionPad2d(0) is replaced by Identity (no-op; keeps Sequential indices)
  * forward(mode=...) selects the upsample variant:
      'orig' : upstream default  interpolate(size=<explicit>, align_corners=True)
      'ac'   : interpolate(scale_factor=2, align_corners=True)   (== orig when H,W % 4 == 0)
      'hp'   : interpolate(scale_factor=2, align_corners=False)  (upstream align_corners=False branch)
"""
import torch
from torch import nn
import torch.nn.functional as F


class ConvNormLReLU(nn.Sequential):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, groups=1, bias=False):
        pad = nn.Identity() if padding == 0 else nn.ReflectionPad2d(padding)
        super().__init__(
            pad,
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=0, groups=groups, bias=bias),
            nn.GroupNorm(num_groups=1, num_channels=out_ch, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )


class InvertedResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, expansion_ratio=2):
        super().__init__()
        self.use_res_connect = in_ch == out_ch
        b = int(round(in_ch * expansion_ratio))
        self.layers = nn.Sequential(
            ConvNormLReLU(in_ch, b, kernel_size=1, padding=0),
            ConvNormLReLU(b, b, groups=b, bias=True),
            nn.Conv2d(b, out_ch, kernel_size=1, padding=0, bias=False),
            nn.GroupNorm(num_groups=1, num_channels=out_ch, affine=True),
        )

    def forward(self, x):
        y = self.layers(x)
        return x + y if self.use_res_connect else y


class Generator(nn.Module):
    def __init__(self, mode='orig'):
        super().__init__()
        self.mode = mode
        self.block_a = nn.Sequential(ConvNormLReLU(3, 32, kernel_size=7, padding=3),
                                     ConvNormLReLU(32, 64, stride=2, padding=(0, 1, 0, 1)),
                                     ConvNormLReLU(64, 64))
        self.block_b = nn.Sequential(ConvNormLReLU(64, 128, stride=2, padding=(0, 1, 0, 1)),
                                     ConvNormLReLU(128, 128))
        self.block_c = nn.Sequential(ConvNormLReLU(128, 128),
                                     InvertedResBlock(128, 256, 2), InvertedResBlock(256, 256, 2),
                                     InvertedResBlock(256, 256, 2), InvertedResBlock(256, 256, 2),
                                     ConvNormLReLU(256, 128))
        self.block_d = nn.Sequential(ConvNormLReLU(128, 128), ConvNormLReLU(128, 128))
        self.block_e = nn.Sequential(ConvNormLReLU(128, 64), ConvNormLReLU(64, 64),
                                     ConvNormLReLU(64, 32, kernel_size=7, padding=3))
        self.out_layer = nn.Sequential(nn.Conv2d(32, 3, kernel_size=1, stride=1, padding=0, bias=False), nn.Tanh())

    def _up(self, x, size):
        if self.mode == 'orig':
            return F.interpolate(x, size, mode='bilinear', align_corners=True)
        return F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=(self.mode == 'ac'))

    def forward(self, x):
        out = self.block_a(x)
        half = out.size()[-2:]
        out = self.block_c(self.block_b(out))
        out = self.block_d(self._up(out, half))
        out = self.block_e(self._up(out, x.size()[-2:]))
        return self.out_layer(out)


def load(weights, mode='orig'):
    m = Generator(mode).eval()
    sd = torch.load(weights, map_location='cpu', weights_only=True)
    m.load_state_dict(sd, strict=True)
    return m
