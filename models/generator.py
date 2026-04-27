import torch
import torch.nn as nn
from typing import Optional

from config import Config


class ResidualBlock(nn.Module):
    def __init__(self, num_channels: int):
        super(ResidualBlock, self).__init__()
        
        self.conv1 = nn.Conv2d(
            num_channels, num_channels, 
            kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(num_channels)
        self.prelu = nn.PReLU()
        
        self.conv2 = nn.Conv2d(
            num_channels, num_channels, 
            kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(num_channels)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.prelu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out = out + identity
        return out


class UpsampleBlock(nn.Module):
    def __init__(self, num_channels: int, upsample_factor: int = 2):
        super(UpsampleBlock, self).__init__()
        
        self.conv = nn.Conv2d(
            num_channels, num_channels * upsample_factor ** 2,
            kernel_size=3, stride=1, padding=1, bias=False
        )
        self.pixel_shuffle = nn.PixelShuffle(upsample_factor)
        self.prelu = nn.PReLU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        out = self.pixel_shuffle(out)
        out = self.prelu(out)
        return out


class Generator(nn.Module):
    def __init__(
        self,
        num_res_blocks: int = 16,
        num_channels: int = 64,
        num_upsamples: int = 2,
        in_channels: int = 3,
        out_channels: int = 3
    ):
        super(Generator, self).__init__()
        
        self.num_res_blocks = num_res_blocks
        self.num_channels = num_channels
        self.num_upsamples = num_upsamples
        
        self.conv1 = nn.Conv2d(
            in_channels, num_channels,
            kernel_size=9, stride=1, padding=4, bias=False
        )
        self.prelu1 = nn.PReLU()
        
        self.res_blocks = self._make_res_blocks(num_res_blocks, num_channels)
        
        self.conv2 = nn.Conv2d(
            num_channels, num_channels,
            kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(num_channels)
        
        self.upsample_blocks = self._make_upsample_blocks(num_upsamples, num_channels)
        
        self.conv3 = nn.Conv2d(
            num_channels, out_channels,
            kernel_size=9, stride=1, padding=4, bias=False
        )
        self.tanh = nn.Tanh()
    
    def _make_res_blocks(self, num_blocks: int, num_channels: int) -> nn.Sequential:
        blocks = []
        for _ in range(num_blocks):
            blocks.append(ResidualBlock(num_channels))
        return nn.Sequential(*blocks)
    
    def _make_upsample_blocks(self, num_blocks: int, num_channels: int) -> nn.Sequential:
        blocks = []
        for _ in range(num_blocks):
            blocks.append(UpsampleBlock(num_channels, upsample_factor=2))
        return nn.Sequential(*blocks)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.prelu1(out)
        
        identity = out
        
        out = self.res_blocks(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out = out + identity
        
        out = self.upsample_blocks(out)
        
        out = self.conv3(out)
        out = self.tanh(out)
        
        return out


def get_generator(config: Optional[Config] = None, **kwargs) -> Generator:
    if config is not None:
        model_config = config.model.generator
        params = {
            'num_res_blocks': model_config.num_res_blocks,
            'num_channels': model_config.num_channels,
            'num_upsamples': model_config.num_upsamples
        }
        params.update(kwargs)
    else:
        params = kwargs
    
    return Generator(**params)
