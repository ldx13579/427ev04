import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List
import math


class ContinuousKernelPredictor(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        kernel_size: int = 21,
        base_channels: int = 64,
        num_res_blocks: int = 6
    ):
        super().__init__()
        
        self.kernel_size = kernel_size
        
        self.conv_first = nn.Sequential(
            nn.Conv2d(in_channels + 2, base_channels, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        self.res_blocks = nn.Sequential(*[
            nn.Sequential(
                nn.Conv2d(base_channels, base_channels, 3, 1, 1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(base_channels, base_channels, 3, 1, 1)
            ) for _ in range(num_res_blocks)
        ])
        
        self.kernel_predictor = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels, kernel_size * kernel_size, 1)
        )
        
        self.noise_predictor = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(base_channels, base_channels // 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(base_channels // 2, 1),
            nn.Softplus()
        )
    
    def forward(
        self,
        x: torch.Tensor,
        scale_factor: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = x.shape
        
        scale_map_h = torch.ones(b, 1, h, w, device=x.device) * scale_factor.view(-1, 1, 1, 1)
        scale_map_w = torch.ones(b, 1, h, w, device=x.device) * scale_factor.view(-1, 1, 1, 1)
        
        x_with_scale = torch.cat([x, scale_map_h, scale_map_w], dim=1)
        
        feat = self.conv_first(x_with_scale)
        
        res_feat = feat
        for res_block in self.res_blocks:
            res_feat = res_feat + res_block(res_feat)
        
        kernel = self.kernel_predictor(res_feat)
        kernel = F.softmax(kernel, dim=1)
        kernel = kernel.view(b, 1, self.kernel_size, self.kernel_size, h, w)
        
        noise_level = self.noise_predictor(res_feat)
        
        return kernel, noise_level


class ReversibleDegradationNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        kernel_size: int = 21,
        base_channels: int = 64,
        num_res_blocks: int = 6
    ):
        super().__init__()
        
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        
        self.kernel_predictor = ContinuousKernelPredictor(
            in_channels=in_channels,
            kernel_size=kernel_size,
            base_channels=base_channels,
            num_res_blocks=num_res_blocks
        )
        
        self.inverse_generator = nn.Sequential(
            nn.Conv2d(in_channels + 1, base_channels, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels, base_channels * 2, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 4, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels * 4, base_channels * 2, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels * 2, in_channels, 3, 1, 1),
            nn.Tanh()
        )
    
    def _apply_kernel(
        self,
        x: torch.Tensor,
        kernel: torch.Tensor
    ) -> torch.Tensor:
        b, c, h, w = x.shape
        _, _, kh, kw, _, _ = kernel.shape
        
        x_pad = F.pad(x, (self.padding, self.padding, self.padding, self.padding), mode='reflect')
        
        output = torch.zeros_like(x)
        
        for i in range(h):
            for j in range(w):
                patch = x_pad[:, :, i:i+kh, j:j+kw]
                k = kernel[:, :, :, :, i, j]
                output[:, :, i, j] = torch.sum(patch * k, dim=(2, 3))
        
        return output
    
    def _apply_kernel_efficient(
        self,
        x: torch.Tensor,
        kernel: torch.Tensor
    ) -> torch.Tensor:
        b, c, h, w = x.shape
        
        x_pad = F.pad(x, (self.padding, self.padding, self.padding, self.padding), mode='reflect')
        
        patches = F.unfold(x_pad, kernel_size=self.kernel_size, padding=0, stride=1)
        patches = patches.view(b, c, self.kernel_size * self.kernel_size, h * w)
        
        kernel_flat = kernel.view(b, 1, self.kernel_size * self.kernel_size, h * w)
        
        output = torch.sum(patches * kernel_flat, dim=2)
        output = output.view(b, c, h, w)
        
        return output
    
    def degrade(
        self,
        x: torch.Tensor,
        scale_factor: float = 4.0,
        add_noise: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b = x.shape[0]
        scale_tensor = torch.tensor([scale_factor] * b, device=x.device)
        
        kernel, noise_level = self.kernel_predictor(x, scale_tensor)
        
        x_blur = self._apply_kernel_efficient(x, kernel)
        
        target_size = (
            int(x.shape[2] / scale_factor),
            int(x.shape[3] / scale_factor)
        )
        x_lr = F.interpolate(
            x_blur,
            size=target_size,
            mode='bicubic',
            align_corners=False
        )
        
        if add_noise:
            noise = torch.randn_like(x_lr) * noise_level.view(-1, 1, 1, 1)
            x_lr_noisy = x_lr + noise
            return x_lr_noisy, kernel, noise_level
        
        return x_lr, kernel, noise_level
    
    def restore(
        self,
        x_lr: torch.Tensor,
        scale_factor: float = 4.0,
        target_size: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        if target_size is None:
            target_size = (
                int(x_lr.shape[2] * scale_factor),
                int(x_lr.shape[3] * scale_factor)
            )
        
        x_upsampled = F.interpolate(
            x_lr,
            size=target_size,
            mode='bicubic',
            align_corners=False
        )
        
        b = x_lr.shape[0]
        scale_tensor = torch.tensor([scale_factor] * b, device=x_lr.device)
        scale_map = torch.ones(b, 1, target_size[0], target_size[1], device=x_lr.device) * scale_factor.view(-1, 1, 1, 1)
        
        x_with_scale = torch.cat([x_upsampled, scale_map], dim=1)
        
        x_restored = self.inverse_generator(x_with_scale)
        
        return x_restored
    
    def forward(
        self,
        x: torch.Tensor,
        scale_factor: float = 4.0,
        mode: str = 'degrade'
    ) -> Tuple[torch.Tensor, ...]:
        if mode == 'degrade':
            return self.degrade(x, scale_factor)
        elif mode == 'restore':
            return self.restore(x, scale_factor), None, None
        else:
            raise ValueError(f"Unknown mode: {mode}")


class LearnedDegradation(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        num_blocks: int = 8
    ):
        super().__init__()
        
        layers = [
            nn.Conv2d(in_channels, base_channels, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True)
        ]
        
        for _ in range(num_blocks):
            layers.extend([
                nn.Conv2d(base_channels, base_channels, 3, 1, 1),
                nn.LeakyReLU(0.2, inplace=True)
            ])
        
        layers.append(nn.Conv2d(base_channels, in_channels, 3, 1, 1))
        
        self.degradation_net = nn.Sequential(*layers)
        
        self.scale_embedding = nn.Sequential(
            nn.Linear(1, base_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(base_channels, base_channels)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        scale_factor: float
    ) -> torch.Tensor:
        b = x.shape[0]
        scale_tensor = torch.tensor([scale_factor] * b, device=x.device, dtype=torch.float32)
        scale_emb = self.scale_embedding(scale_tensor.view(-1, 1))
        scale_emb = scale_emb.view(b, -1, 1, 1)
        
        feat = self.degradation_net[0](x) + scale_emb
        feat = self.degradation_net[1](feat)
        
        for i in range(2, len(self.degradation_net) - 1, 2):
            feat = self.degradation_net[i](feat)
            feat = self.degradation_net[i + 1](feat)
        
        degraded = self.degradation_net[-1](feat)
        
        return degraded


def get_reversible_degradation_net(
    config=None,
    **kwargs
) -> ReversibleDegradationNet:
    if config is not None:
        degradation_config = getattr(config, 'degradation', None)
        
        if degradation_config is not None:
            params = {
                'in_channels': getattr(degradation_config, 'in_channels', 3),
                'out_channels': getattr(degradation_config, 'out_channels', 3),
                'kernel_size': getattr(degradation_config, 'kernel_size', 21),
                'base_channels': getattr(degradation_config, 'base_channels', 64),
                'num_res_blocks': getattr(degradation_config, 'num_res_blocks', 6)
            }
            params.update(kwargs)
        else:
            params = kwargs
    else:
        params = kwargs
    
    return ReversibleDegradationNet(**params)


def get_learned_degradation(
    config=None,
    **kwargs
) -> LearnedDegradation:
    if config is not None:
        degradation_config = getattr(config, 'degradation', None)
        
        if degradation_config is not None:
            params = {
                'in_channels': getattr(degradation_config, 'in_channels', 3),
                'base_channels': getattr(degradation_config, 'base_channels', 64),
                'num_blocks': getattr(degradation_config, 'num_blocks', 8)
            }
            params.update(kwargs)
        else:
            params = kwargs
    else:
        params = kwargs
    
    return LearnedDegradation(**params)
