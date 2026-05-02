import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple
import math


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
    
    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class Block(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_emb_dim: int, groups: int = 8):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_ch)
        )
        
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm1 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        
        self.shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
    
    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.norm1(F.silu(self.conv1(x)))
        
        time_emb = self.time_mlp(t)[:, :, None, None]
        h = h + time_emb
        
        h = self.norm2(F.silu(self.conv2(h)))
        
        return h + self.shortcut(x)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int = 4, dim_head: int = 32):
        super().__init__()
        self.heads = heads
        hidden_dim = dim_head * heads
        
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias=False)
        self.to_out = nn.Conv2d(hidden_dim, dim, 1)
        
        self.norm = nn.GroupNorm(1, dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        
        x_norm = self.norm(x)
        qkv = self.to_qkv(x_norm).chunk(3, dim=1)
        q, k, v = map(lambda t: t.view(b, self.heads, -1, h * w), qkv)
        
        q = q.permute(0, 1, 3, 2)
        k = k.permute(0, 1, 3, 2)
        v = v.permute(0, 1, 3, 2)
        
        q = q * (k.shape[-1] ** -0.5)
        attn = q @ k.transpose(-1, -2)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).permute(0, 1, 3, 2)
        
        out = out.view(b, -1, h, w)
        out = self.to_out(out)
        
        return out + x


class Downsample(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, 4, 2, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        return self.conv(x)


class DiffusionUNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        init_dim: int = 64,
        dim_mults: Tuple[int, ...] = (1, 2, 4, 8),
        groups: int = 8,
        with_attn: Tuple[bool, ...] = (False, False, True, True)
    ):
        super().__init__()
        
        self.init_conv = nn.Conv2d(in_channels, init_dim, 3, padding=1)
        
        dims = [init_dim, *[init_dim * m for m in dim_mults]]
        time_dim = init_dim * 4
        
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(init_dim),
            nn.Linear(init_dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim)
        )
        
        self.downs = nn.ModuleList([])
        num_resolutions = len(dims) - 1
        
        for i in range(num_resolutions):
            in_ch = dims[i]
            out_ch = dims[i + 1]
            
            has_attn = with_attn[i] if i < len(with_attn) else False
            
            self.downs.append(nn.ModuleList([
                Block(in_ch, out_ch, time_emb_dim=time_dim, groups=groups),
                Block(out_ch, out_ch, time_emb_dim=time_dim, groups=groups),
                Attention(out_ch) if has_attn else nn.Identity(),
                Downsample(out_ch) if i < num_resolutions - 1 else nn.Identity()
            ]))
        
        mid_dim = dims[-1]
        self.mid_block1 = Block(mid_dim, mid_dim, time_emb_dim=time_dim, groups=groups)
        self.mid_attn = Attention(mid_dim)
        self.mid_block2 = Block(mid_dim, mid_dim, time_emb_dim=time_dim, groups=groups)
        
        self.ups = nn.ModuleList([])
        
        for i in reversed(range(num_resolutions)):
            in_ch = dims[i + 1]
            out_ch = dims[i]
            
            has_attn = with_attn[i] if i < len(with_attn) else False
            
            self.ups.append(nn.ModuleList([
                Block(out_ch * 2, out_ch, time_emb_dim=time_dim, groups=groups),
                Block(out_ch, out_ch, time_emb_dim=time_dim, groups=groups),
                Attention(out_ch) if has_attn else nn.Identity(),
                Upsample(out_ch) if i > 0 else nn.Identity()
            ]))
        
        self.final_conv = nn.Sequential(
            nn.GroupNorm(groups, init_dim),
            nn.SiLU(),
            nn.Conv2d(init_dim, out_channels, 3, padding=1)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        time: torch.Tensor
    ) -> torch.Tensor:
        t = self.time_mlp(time)
        
        x = self.init_conv(x)
        
        h = []
        
        for block1, block2, attn, downsample in self.downs:
            x = block1(x, t)
            x = block2(x, t)
            x = attn(x)
            h.append(x)
            x = downsample(x)
        
        x = self.mid_block1(x, t)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t)
        
        for block1, block2, attn, upsample in self.ups:
            x = torch.cat((x, h.pop()), dim=1)
            x = block1(x, t)
            x = block2(x, t)
            x = attn(x)
            x = upsample(x)
        
        return self.final_conv(x)


def get_diffusion_unet(
    config=None,
    in_channels: int = 3,
    out_channels: int = 3,
    **kwargs
) -> DiffusionUNet:
    if config is not None:
        diffusion_config = getattr(config, 'diffusion', None)
        
        if diffusion_config is not None:
            params = {
                'in_channels': in_channels,
                'out_channels': out_channels,
                'init_dim': getattr(diffusion_config, 'init_dim', 64),
                'dim_mults': tuple(getattr(diffusion_config, 'dim_mults', [1, 2, 4, 8])),
                'groups': getattr(diffusion_config, 'groups', 8),
                'with_attn': tuple(getattr(diffusion_config, 'with_attn', [False, False, True, True]))
            }
            params.update(kwargs)
        else:
            params = {
                'in_channels': in_channels,
                'out_channels': out_channels,
                **kwargs
            }
    else:
        params = {
            'in_channels': in_channels,
            'out_channels': out_channels,
            **kwargs
        }
    
    return DiffusionUNet(**params)
