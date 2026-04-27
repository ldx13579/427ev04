import torch
import torch.nn as nn
from typing import Optional

from config import Config


class PixelLoss(nn.Module):
    def __init__(
        self,
        loss_type: str = 'l1',
        reduction: str = 'mean'
    ):
        super(PixelLoss, self).__init__()
        
        self.loss_type = loss_type.lower()
        
        if self.loss_type == 'l1':
            self.loss = nn.L1Loss(reduction=reduction)
        elif self.loss_type == 'mse':
            self.loss = nn.MSELoss(reduction=reduction)
        else:
            raise ValueError(f"Unsupported pixel loss type: {loss_type}")
    
    def forward(
        self,
        output: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        return self.loss(output, target)


def get_pixel_loss(config: Optional[Config] = None, **kwargs) -> PixelLoss:
    if config is not None:
        loss_config = config.loss
        params = {
            'loss_type': loss_config.pixel_loss
        }
        params.update(kwargs)
    else:
        params = kwargs
    
    return PixelLoss(**params)
