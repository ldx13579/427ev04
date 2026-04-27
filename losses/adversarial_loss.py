import torch
import torch.nn as nn
from typing import Optional, Tuple

from config import Config


class AdversarialLoss(nn.Module):
    def __init__(
        self,
        loss_type: str = 'bce',
        reduction: str = 'mean',
        smooth_label: bool = False,
        smooth_factor: float = 0.1
    ):
        super(AdversarialLoss, self).__init__()
        
        self.loss_type = loss_type.lower()
        self.smooth_label = smooth_label
        self.smooth_factor = smooth_factor
        
        if self.loss_type == 'bce':
            self.loss = nn.BCEWithLogitsLoss(reduction=reduction)
        elif self.loss_type == 'mse':
            self.loss = nn.MSELoss(reduction=reduction)
        elif self.loss_type == 'lsgan':
            self.loss = nn.MSELoss(reduction=reduction)
        else:
            raise ValueError(f"Unsupported adversarial loss type: {loss_type}")
    
    def get_labels(
        self,
        batch_size: int,
        is_real: bool,
        device: torch.device
    ) -> torch.Tensor:
        if self.loss_type in ['bce', 'lsgan']:
            if is_real:
                if self.smooth_label:
                    labels = torch.full(
                        (batch_size, 1), 
                        1.0 - self.smooth_factor, 
                        device=device
                    )
                else:
                    labels = torch.full((batch_size, 1), 1.0, device=device)
            else:
                if self.smooth_label:
                    labels = torch.full(
                        (batch_size, 1), 
                        self.smooth_factor, 
                        device=device
                    )
                else:
                    labels = torch.full((batch_size, 1), 0.0, device=device)
        
        elif self.loss_type == 'mse':
            if is_real:
                labels = torch.full((batch_size, 1), 1.0, device=device)
            else:
                labels = torch.full((batch_size, 1), -1.0, device=device)
        
        return labels
    
    def forward_discriminator(
        self,
        real_pred: torch.Tensor,
        fake_pred: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = real_pred.size(0)
        device = real_pred.device
        
        real_labels = self.get_labels(batch_size, is_real=True, device=device)
        fake_labels = self.get_labels(batch_size, is_real=False, device=device)
        
        loss_real = self.loss(real_pred, real_labels)
        loss_fake = self.loss(fake_pred, fake_labels)
        
        total_loss = (loss_real + loss_fake) / 2
        
        return total_loss, loss_real, loss_fake
    
    def forward_generator(
        self,
        fake_pred: torch.Tensor
    ) -> torch.Tensor:
        batch_size = fake_pred.size(0)
        device = fake_pred.device
        
        real_labels = self.get_labels(batch_size, is_real=True, device=device)
        
        loss = self.loss(fake_pred, real_labels)
        
        return loss
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        return self.loss(pred, target)


def get_adversarial_loss(config: Optional[Config] = None, **kwargs) -> AdversarialLoss:
    if config is not None:
        loss_config = config.loss
        params = {
            'loss_type': loss_config.adversarial_loss
        }
        params.update(kwargs)
    else:
        params = kwargs
    
    return AdversarialLoss(**params)
