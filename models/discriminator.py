import torch
import torch.nn as nn
from typing import Optional

from config import Config


class DiscriminatorBlock(nn.Module):
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        stride: int = 1,
        use_batch_norm: bool = True
    ):
        super(DiscriminatorBlock, self).__init__()
        
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.use_batch_norm = use_batch_norm
        
        if use_batch_norm:
            self.bn = nn.BatchNorm2d(out_channels)
        
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        if self.use_batch_norm:
            out = self.bn(out)
        out = self.leaky_relu(out)
        return out


class Discriminator(nn.Module):
    def __init__(
        self,
        num_channels: int = 64,
        num_blocks: int = 4,
        in_channels: int = 3,
        image_size: int = 256
    ):
        super(Discriminator, self).__init__()
        
        self.num_channels = num_channels
        self.num_blocks = num_blocks
        self.in_channels = in_channels
        self.image_size = image_size
        
        layers = []
        
        layers.append(DiscriminatorBlock(
            in_channels, num_channels, 
            stride=1, use_batch_norm=False
        ))
        
        current_channels = num_channels
        for i in range(num_blocks):
            out_channels = current_channels * 2
            
            layers.append(DiscriminatorBlock(
                current_channels, out_channels, stride=2
            ))
            
            layers.append(DiscriminatorBlock(
                out_channels, out_channels, stride=1
            ))
            
            current_channels = out_channels
        
        self.features = nn.Sequential(*layers)
        
        final_size = image_size // (2 ** num_blocks)
        
        self.classifier = nn.Sequential(
            nn.Linear(current_channels * final_size * final_size, 1024),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Linear(1024, 1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.features(x)
        out = out.view(out.size(0), -1)
        out = self.classifier(out)
        return out


def get_discriminator(config: Optional[Config] = None, **kwargs) -> Discriminator:
    if config is not None:
        model_config = config.model.discriminator
        params = {
            'num_channels': model_config.num_channels,
            'num_blocks': model_config.num_blocks
        }
        params.update(kwargs)
    else:
        params = kwargs
    
    return Discriminator(**params)
