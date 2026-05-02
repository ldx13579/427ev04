import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict

from config import Config


class CycleConsistencyLoss(nn.Module):
    def __init__(
        self,
        scale_factor: int = 4,
        loss_type: str = 'l1',
        reduction: str = 'mean'
    ):
        super(CycleConsistencyLoss, self).__init__()
        
        self.scale_factor = scale_factor
        self.loss_type = loss_type.lower()
        
        if self.loss_type == 'l1':
            self.loss = nn.L1Loss(reduction=reduction)
        elif self.loss_type == 'mse':
            self.loss = nn.MSELoss(reduction=reduction)
        else:
            raise ValueError(f"Unsupported cycle loss type: {loss_type}")
    
    def _downsample(self, x: torch.Tensor) -> torch.Tensor:
        lr_size = (x.size(2) // self.scale_factor, x.size(3) // self.scale_factor)
        
        lr_image = F.interpolate(
            x,
            size=lr_size,
            mode='bicubic',
            align_corners=False
        )
        
        return lr_image
    
    def forward(
        self,
        sr_image: torch.Tensor,
        original_lr: torch.Tensor
    ) -> torch.Tensor:
        reconstructed_lr = self._downsample(sr_image)
        
        loss = self.loss(reconstructed_lr, original_lr)
        
        return loss


class FeatureConsistencyLoss(nn.Module):
    def __init__(
        self,
        feature_extractor: nn.Module,
        loss_type: str = 'l1',
        reduction: str = 'mean'
    ):
        super(FeatureConsistencyLoss, self).__init__()
        
        self.feature_extractor = feature_extractor
        self.loss_type = loss_type.lower()
        
        if self.loss_type == 'l1':
            self.loss = nn.L1Loss(reduction=reduction)
        elif self.loss_type == 'mse':
            self.loss = nn.MSELoss(reduction=reduction)
        else:
            raise ValueError(f"Unsupported feature consistency loss type: {loss_type}")
        
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
    
    def forward(
        self,
        sr_image: torch.Tensor,
        original_lr: torch.Tensor,
        scale_factor: int = 4
    ) -> torch.Tensor:
        import torch.nn.functional as F
        
        lr_size = (sr_image.size(2) // scale_factor, sr_image.size(3) // scale_factor)
        reconstructed_lr = F.interpolate(
            sr_image,
            size=lr_size,
            mode='bicubic',
            align_corners=False
        )
        
        original_features = self.feature_extractor(original_lr)
        reconstructed_features = self.feature_extractor(reconstructed_lr)
        
        loss = self.loss(reconstructed_features, original_features)
        
        return loss


class DualContrastiveLoss(nn.Module):
    def __init__(
        self,
        cycle_loss: CycleConsistencyLoss,
        feature_consistency_loss: FeatureConsistencyLoss,
        cycle_weight: float = 1.0,
        feature_weight: float = 0.1
    ):
        super(DualContrastiveLoss, self).__init__()
        
        self.cycle_loss = cycle_loss
        self.feature_consistency_loss = feature_consistency_loss
        self.cycle_weight = cycle_weight
        self.feature_weight = feature_weight
    
    def forward(
        self,
        sr_image: torch.Tensor,
        original_lr: torch.Tensor,
        scale_factor: int = 4
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss_cycle = self.cycle_loss(sr_image, original_lr)
        
        if self.feature_consistency_loss is not None:
            loss_feature = self.feature_consistency_loss(sr_image, original_lr, scale_factor)
        else:
            loss_feature = torch.tensor(0.0, device=sr_image.device)
        
        total_loss = (
            self.cycle_weight * loss_cycle +
            self.feature_weight * loss_feature
        )
        
        loss_dict = {
            'total': total_loss.item(),
            'cycle': loss_cycle.item(),
            'feature': loss_feature.item() if isinstance(loss_feature, torch.Tensor) else 0.0
        }
        
        return total_loss, loss_dict


def get_cycle_consistency_loss(
    config: Optional[Config] = None,
    **kwargs
) -> CycleConsistencyLoss:
    if config is not None:
        loss_config = config.loss
        data_config = config.data
        
        params = {
            'scale_factor': data_config.scale_factor,
            'loss_type': getattr(loss_config, 'cycle_loss', 'l1')
        }
        params.update(kwargs)
    else:
        params = kwargs
        params.setdefault('scale_factor', 4)
        params.setdefault('loss_type', 'l1')
    
    return CycleConsistencyLoss(**params)


def get_feature_consistency_loss(
    config: Optional[Config] = None,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    **kwargs
) -> Optional[FeatureConsistencyLoss]:
    if config is not None:
        model_config = getattr(config.model, 'feature_encoder', None)
        
        if model_config is None or not getattr(model_config, 'use_encoder', False):
            return None
        
        from losses.perceptual_loss import VGGFeatureExtractor
        
        feature_extractor = VGGFeatureExtractor(
            feature_layer=getattr(model_config, 'encoder_layer', 'relu4_4'),
            device=device
        )
        
        loss_config = config.loss
        params = {
            'feature_extractor': feature_extractor,
            'loss_type': getattr(loss_config, 'feature_consistency_loss', 'l1')
        }
        params.update(kwargs)
    else:
        feature_extractor = kwargs.pop('feature_extractor', None)
        if feature_extractor is None:
            return None
        
        params = {'feature_extractor': feature_extractor}
        params.update(kwargs)
    
    return FeatureConsistencyLoss(**params)


def get_dual_contrastive_loss(
    config: Optional[Config] = None,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    **kwargs
) -> DualContrastiveLoss:
    cycle_loss = kwargs.pop('cycle_loss', None)
    feature_consistency_loss = kwargs.pop('feature_consistency_loss', None)
    
    if cycle_loss is None:
        cycle_loss = get_cycle_consistency_loss(config, **kwargs)
    
    if feature_consistency_loss is None and config is not None:
        feature_consistency_loss = get_feature_consistency_loss(config, device, **kwargs)
    
    if config is not None:
        loss_config = config.loss
        params = {
            'cycle_loss': cycle_loss,
            'feature_consistency_loss': feature_consistency_loss,
            'cycle_weight': getattr(loss_config, 'cycle_weight', 1.0),
            'feature_weight': getattr(loss_config, 'feature_consistency_weight', 0.1)
        }
        params.update(kwargs)
    else:
        params = {
            'cycle_loss': cycle_loss,
            'feature_consistency_loss': feature_consistency_loss
        }
        params.update(kwargs)
    
    return DualContrastiveLoss(**params)
