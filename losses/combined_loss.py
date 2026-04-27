import torch
import torch.nn as nn
from typing import Optional, Dict, Tuple

from config import Config
from .pixel_loss import PixelLoss, get_pixel_loss
from .perceptual_loss import PerceptualLoss, get_perceptual_loss
from .adversarial_loss import AdversarialLoss, get_adversarial_loss


class CombinedLoss(nn.Module):
    def __init__(
        self,
        pixel_loss: PixelLoss,
        perceptual_loss: PerceptualLoss,
        adversarial_loss: AdversarialLoss,
        pixel_weight: float = 1.0,
        content_weight: float = 1.0,
        adversarial_weight: float = 1e-3
    ):
        super(CombinedLoss, self).__init__()
        
        self.pixel_loss = pixel_loss
        self.perceptual_loss = perceptual_loss
        self.adversarial_loss = adversarial_loss
        
        self.pixel_weight = pixel_weight
        self.content_weight = content_weight
        self.adversarial_weight = adversarial_weight
    
    def forward_generator(
        self,
        fake_image: torch.Tensor,
        real_image: torch.Tensor,
        fake_pred: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss_pixel = self.pixel_loss(fake_image, real_image)
        loss_perceptual = self.perceptual_loss(fake_image, real_image)
        loss_adversarial = self.adversarial_loss.forward_generator(fake_pred)
        
        total_loss = (
            self.pixel_weight * loss_pixel +
            self.content_weight * loss_perceptual +
            self.adversarial_weight * loss_adversarial
        )
        
        loss_dict = {
            'total': total_loss.item(),
            'pixel': loss_pixel.item(),
            'perceptual': loss_perceptual.item(),
            'adversarial': loss_adversarial.item()
        }
        
        return total_loss, loss_dict
    
    def forward_discriminator(
        self,
        real_pred: torch.Tensor,
        fake_pred: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        total_loss, loss_real, loss_fake = self.adversarial_loss.forward_discriminator(
            real_pred, fake_pred
        )
        
        loss_dict = {
            'total': total_loss.item(),
            'real': loss_real.item(),
            'fake': loss_fake.item()
        }
        
        return total_loss, loss_dict
    
    def compute_pixel_loss(
        self,
        fake_image: torch.Tensor,
        real_image: torch.Tensor
    ) -> torch.Tensor:
        return self.pixel_loss(fake_image, real_image)
    
    def compute_perceptual_loss(
        self,
        fake_image: torch.Tensor,
        real_image: torch.Tensor
    ) -> torch.Tensor:
        return self.perceptual_loss(fake_image, real_image)


def get_combined_loss(
    config: Optional[Config] = None,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    **kwargs
) -> CombinedLoss:
    if config is not None:
        loss_config = config.loss
        
        pixel_loss = get_pixel_loss(config)
        perceptual_loss = get_perceptual_loss(config, device=device)
        adversarial_loss = get_adversarial_loss(config)
        
        params = {
            'pixel_loss': pixel_loss,
            'perceptual_loss': perceptual_loss,
            'adversarial_loss': adversarial_loss,
            'pixel_weight': loss_config.pixel_weight,
            'content_weight': loss_config.content_weight,
            'adversarial_weight': loss_config.adversarial_weight
        }
        params.update(kwargs)
    else:
        pixel_loss = kwargs.pop('pixel_loss', None)
        perceptual_loss = kwargs.pop('perceptual_loss', None)
        adversarial_loss = kwargs.pop('adversarial_loss', None)
        
        if pixel_loss is None:
            pixel_loss = PixelLoss()
        if perceptual_loss is None:
            perceptual_loss = get_perceptual_loss(device=device)
        if adversarial_loss is None:
            adversarial_loss = AdversarialLoss()
        
        params = {
            'pixel_loss': pixel_loss,
            'perceptual_loss': perceptual_loss,
            'adversarial_loss': adversarial_loss
        }
        params.update(kwargs)
    
    return CombinedLoss(**params)
