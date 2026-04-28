import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple, Dict

from config import Config


class MultiscaleDiscriminator(nn.Module):
    def __init__(
        self,
        num_channels: int = 64,
        num_blocks: int = 4,
        in_channels: int = 3,
        image_size: int = 256,
        num_scales: int = 3,
        scale_factors: Optional[List[float]] = None,
        use_shared_features: bool = False
    ):
        super(MultiscaleDiscriminator, self).__init__()
        
        self.num_channels = num_channels
        self.num_blocks = num_blocks
        self.in_channels = in_channels
        self.image_size = image_size
        self.num_scales = num_scales
        self.use_shared_features = use_shared_features
        
        if scale_factors is None:
            self.scale_factors = [1.0 / (2 ** i) for i in range(num_scales)]
        else:
            if len(scale_factors) != num_scales:
                raise ValueError(f"scale_factors length ({len(scale_factors)}) must match num_scales ({num_scales})")
            self.scale_factors = scale_factors
        
        self.discriminators = nn.ModuleList()
        
        for scale_idx, scale_factor in enumerate(self.scale_factors):
            scaled_image_size = int(image_size * scale_factor)
            
            disc = SingleScaleDiscriminator(
                num_channels=num_channels,
                num_blocks=num_blocks,
                in_channels=in_channels,
                image_size=scaled_image_size,
                scale_idx=scale_idx
            )
            
            self.discriminators.append(disc)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def _create_image_pyramid(self, x: torch.Tensor) -> List[torch.Tensor]:
        pyramid = []
        
        for scale_factor in self.scale_factors:
            if scale_factor == 1.0:
                pyramid.append(x)
            else:
                scaled_h = int(x.size(2) * scale_factor)
                scaled_w = int(x.size(3) * scale_factor)
                scaled_image = F.interpolate(
                    x, 
                    size=(scaled_h, scaled_w),
                    mode='bilinear',
                    align_corners=False
                )
                pyramid.append(scaled_image)
        
        return pyramid
    
    def forward(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], Dict[str, List[torch.Tensor]]]:
        image_pyramid = self._create_image_pyramid(x)
        
        outputs = []
        features = {'global': [], 'local': []}
        
        for idx, (disc, scaled_image) in enumerate(zip(self.discriminators, image_pyramid)):
            output, disc_features = disc(scaled_image)
            outputs.append(output)
            features['global'].append(disc_features['global'])
            features['local'].extend(disc_features['local'])
        
        return outputs, features
    
    def get_num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class SingleScaleDiscriminator(nn.Module):
    def __init__(
        self,
        num_channels: int = 64,
        num_blocks: int = 4,
        in_channels: int = 3,
        image_size: int = 256,
        scale_idx: int = 0
    ):
        super(SingleScaleDiscriminator, self).__init__()
        
        self.num_channels = num_channels
        self.num_blocks = num_blocks
        self.in_channels = in_channels
        self.image_size = image_size
        self.scale_idx = scale_idx
        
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
        
        self.local_classifier = nn.Sequential(
            nn.Conv2d(current_channels, 1, kernel_size=3, stride=1, padding=1),
        )
        
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.global_classifier = nn.Sequential(
            nn.Linear(current_channels, 1024),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Linear(1024, 1)
        )
        
        self.final_channels = current_channels
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        features = self.features(x)
        
        global_features = self.adaptive_pool(features)
        global_features = global_features.view(global_features.size(0), -1)
        global_output = self.global_classifier(global_features)
        
        local_output = self.local_classifier(features)
        
        features_dict = {
            'global': global_features,
            'local': [local_output]
        }
        
        return global_output, features_dict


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


def get_multiscale_discriminator(
    config: Optional[Config] = None,
    **kwargs
) -> MultiscaleDiscriminator:
    if config is not None:
        model_config = getattr(config, 'model', None)
        discriminator_config = getattr(model_config, 'discriminator', None)
        
        if discriminator_config is None:
            discriminator_config = type('DiscriminatorConfig', (), {})()
        
        use_multiscale = getattr(discriminator_config, 'use_multiscale', True)
        
        if not use_multiscale:
            from .discriminator import Discriminator, get_discriminator
            return get_discriminator(config, **kwargs)
        
        params = {
            'num_channels': getattr(discriminator_config, 'num_channels', 64),
            'num_blocks': getattr(discriminator_config, 'num_blocks', 4),
            'num_scales': getattr(discriminator_config, 'num_scales', 3),
            'scale_factors': getattr(discriminator_config, 'scale_factors', None)
        }
        params.update(kwargs)
    else:
        params = kwargs
    
    return MultiscaleDiscriminator(**params)
