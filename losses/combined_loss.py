import torch
import torch.nn as nn
from typing import Optional, Dict, Tuple, List

from config import Config
from .pixel_loss import PixelLoss, get_pixel_loss
from .perceptual_loss import PerceptualLoss, get_perceptual_loss
from .adversarial_loss import AdversarialLoss, get_adversarial_loss
from .cycle_consistency_loss import (
    CycleConsistencyLoss,
    FeatureConsistencyLoss,
    DualContrastiveLoss,
    get_cycle_consistency_loss,
    get_feature_consistency_loss,
    get_dual_contrastive_loss
)


class CombinedLoss(nn.Module):
    def __init__(
        self,
        pixel_loss: PixelLoss,
        perceptual_loss: PerceptualLoss,
        adversarial_loss: AdversarialLoss,
        dual_contrastive_loss: Optional[DualContrastiveLoss] = None,
        pixel_weight: float = 1.0,
        content_weight: float = 1.0,
        adversarial_weight: float = 1e-3,
        cycle_weight: float = 1.0,
        feature_consistency_weight: float = 0.1,
        multiscale_disc_weight: float = 1.0,
        scale_factor: int = 4,
        use_multiscale: bool = True
    ):
        super(CombinedLoss, self).__init__()
        
        self.pixel_loss = pixel_loss
        self.perceptual_loss = perceptual_loss
        self.adversarial_loss = adversarial_loss
        self.dual_contrastive_loss = dual_contrastive_loss
        
        self.pixel_weight = pixel_weight
        self.content_weight = content_weight
        self.adversarial_weight = adversarial_weight
        self.cycle_weight = cycle_weight
        self.feature_consistency_weight = feature_consistency_weight
        self.multiscale_disc_weight = multiscale_disc_weight
        
        self.scale_factor = scale_factor
        self.use_multiscale = use_multiscale
    
    def _compute_multiscale_adversarial_loss_generator(
        self,
        fake_preds: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        total_loss = 0.0
        loss_dict = {}
        
        for scale_idx, fake_pred in enumerate(fake_preds):
            scale_loss = self.adversarial_loss.forward_generator(fake_pred)
            total_loss = total_loss + scale_loss
            loss_dict[f'scale_{scale_idx}'] = scale_loss.item()
        
        avg_loss = total_loss / len(fake_preds)
        loss_dict['avg'] = avg_loss.item()
        
        return avg_loss, loss_dict
    
    def _compute_multiscale_adversarial_loss_discriminator(
        self,
        real_preds: List[torch.Tensor],
        fake_preds: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        total_loss = 0.0
        total_loss_real = 0.0
        total_loss_fake = 0.0
        
        loss_dict = {}
        
        for scale_idx, (real_pred, fake_pred) in enumerate(zip(real_preds, fake_preds)):
            scale_loss, scale_loss_real, scale_loss_fake = self.adversarial_loss.forward_discriminator(
                real_pred, fake_pred
            )
            
            total_loss = total_loss + scale_loss
            total_loss_real = total_loss_real + scale_loss_real
            total_loss_fake = total_loss_fake + scale_loss_fake
            
            loss_dict[f'scale_{scale_idx}'] = scale_loss.item()
            loss_dict[f'scale_{scale_idx}_real'] = scale_loss_real.item()
            loss_dict[f'scale_{scale_idx}_fake'] = scale_loss_fake.item()
        
        avg_loss = total_loss / len(real_preds)
        avg_loss_real = total_loss_real / len(real_preds)
        avg_loss_fake = total_loss_fake / len(real_preds)
        
        loss_dict['avg'] = avg_loss.item()
        loss_dict['avg_real'] = avg_loss_real.item()
        loss_dict['avg_fake'] = avg_loss_fake.item()
        
        return avg_loss, avg_loss_real, avg_loss_fake, loss_dict
    
    def forward_generator(
        self,
        fake_image: torch.Tensor,
        real_image: torch.Tensor,
        fake_pred,
        original_lr: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss_pixel = self.pixel_loss(fake_image, real_image)
        loss_perceptual = self.perceptual_loss(fake_image, real_image)
        
        if self.use_multiscale and isinstance(fake_pred, list):
            loss_adversarial, adv_loss_dict = self._compute_multiscale_adversarial_loss_generator(fake_pred)
        else:
            loss_adversarial = self.adversarial_loss.forward_generator(fake_pred)
            adv_loss_dict = {'total': loss_adversarial.item()}
        
        total_loss = (
            self.pixel_weight * loss_pixel +
            self.content_weight * loss_perceptual +
            self.adversarial_weight * loss_adversarial
        )
        
        loss_cycle = 0.0
        loss_feature = 0.0
        
        if self.dual_contrastive_loss is not None and original_lr is not None:
            dual_loss, dual_loss_dict = self.dual_contrastive_loss(
                fake_image, original_lr, self.scale_factor
            )
            
            loss_cycle = dual_loss_dict['cycle']
            loss_feature = dual_loss_dict['feature']
            
            total_loss = total_loss + self.cycle_weight * loss_cycle
            
            if 'feature' in dual_loss_dict and dual_loss_dict['feature'] > 0:
                total_loss = total_loss + self.feature_consistency_weight * loss_feature
        
        loss_dict = {
            'total': total_loss.item(),
            'pixel': loss_pixel.item(),
            'perceptual': loss_perceptual.item(),
            'adversarial': loss_adversarial.item(),
            'cycle': loss_cycle if isinstance(loss_cycle, float) else loss_cycle.item(),
            'feature': loss_feature if isinstance(loss_feature, float) else loss_feature.item()
        }
        
        for key, value in adv_loss_dict.items():
            loss_dict[f'adversarial_{key}'] = value
        
        return total_loss, loss_dict
    
    def forward_discriminator(
        self,
        real_pred,
        fake_pred
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        if self.use_multiscale and isinstance(real_pred, list) and isinstance(fake_pred, list):
            total_loss, loss_real, loss_fake, loss_dict = self._compute_multiscale_adversarial_loss_discriminator(
                real_pred, fake_pred
            )
        else:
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
        data_config = config.data
        model_config = config.model
        
        pixel_loss = get_pixel_loss(config)
        perceptual_loss = get_perceptual_loss(config, device=device)
        adversarial_loss = get_adversarial_loss(config)
        
        dual_contrastive_loss = get_dual_contrastive_loss(config, device=device)
        
        disc_config = getattr(model_config, 'discriminator', None)
        use_multiscale = getattr(disc_config, 'use_multiscale', True) if disc_config else True
        
        params = {
            'pixel_loss': pixel_loss,
            'perceptual_loss': perceptual_loss,
            'adversarial_loss': adversarial_loss,
            'dual_contrastive_loss': dual_contrastive_loss,
            'pixel_weight': loss_config.pixel_weight,
            'content_weight': loss_config.content_weight,
            'adversarial_weight': loss_config.adversarial_weight,
            'cycle_weight': getattr(loss_config, 'cycle_weight', 1.0),
            'feature_consistency_weight': getattr(loss_config, 'feature_consistency_weight', 0.1),
            'multiscale_disc_weight': getattr(loss_config, 'multiscale_disc_weight', 1.0),
            'scale_factor': data_config.scale_factor,
            'use_multiscale': use_multiscale
        }
        params.update(kwargs)
    else:
        pixel_loss = kwargs.pop('pixel_loss', None)
        perceptual_loss = kwargs.pop('perceptual_loss', None)
        adversarial_loss = kwargs.pop('adversarial_loss', None)
        dual_contrastive_loss = kwargs.pop('dual_contrastive_loss', None)
        
        if pixel_loss is None:
            pixel_loss = PixelLoss()
        if perceptual_loss is None:
            perceptual_loss = get_perceptual_loss(device=device)
        if adversarial_loss is None:
            adversarial_loss = AdversarialLoss()
        
        params = {
            'pixel_loss': pixel_loss,
            'perceptual_loss': perceptual_loss,
            'adversarial_loss': adversarial_loss,
            'dual_contrastive_loss': dual_contrastive_loss
        }
        params.update(kwargs)
    
    return CombinedLoss(**params)
