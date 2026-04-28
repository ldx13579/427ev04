import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import VGG19_Weights
from typing import Optional, List

from config import Config


class VGGFeatureExtractor(nn.Module):
    def __init__(
        self,
        feature_layer: str = 'relu4_4',
        use_normalization: bool = True,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        super(VGGFeatureExtractor, self).__init__()
        
        self.use_normalization = use_normalization
        self.device = device
        
        self.feature_layers = {
            'relu1_1': 2,
            'relu1_2': 4,
            'relu2_1': 7,
            'relu2_2': 9,
            'relu3_1': 12,
            'relu3_2': 14,
            'relu3_3': 16,
            'relu3_4': 18,
            'relu4_1': 21,
            'relu4_2': 23,
            'relu4_3': 25,
            'relu4_4': 27,
            'relu5_1': 30,
            'relu5_2': 32,
            'relu5_3': 34,
            'relu5_4': 36
        }
        
        if feature_layer not in self.feature_layers:
            raise ValueError(f"Unsupported feature layer: {feature_layer}")
        
        self.feature_layer = feature_layer
        self.feature_idx = self.feature_layers[feature_layer]
        
        vgg = models.vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features
        
        self.features = vgg[:self.feature_idx + 1]
        
        for param in self.features.parameters():
            param.requires_grad = False
        
        if self.use_normalization:
            self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
            self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)
        
        self.to(device)
        self.eval()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_normalization:
            x = (x - self.mean) / self.std
        
        return self.features(x)


class PerceptualLoss(nn.Module):
    def __init__(
        self,
        feature_extractor: VGGFeatureExtractor,
        loss_type: str = 'l1',
        reduction: str = 'mean'
    ):
        super(PerceptualLoss, self).__init__()
        
        self.feature_extractor = feature_extractor
        
        if loss_type.lower() == 'l1':
            self.loss = nn.L1Loss(reduction=reduction)
        elif loss_type.lower() == 'mse':
            self.loss = nn.MSELoss(reduction=reduction)
        else:
            raise ValueError(f"Unsupported perceptual loss type: {loss_type}")
    
    def forward(
        self,
        output: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        output_features = self.feature_extractor(output)
        target_features = self.feature_extractor(target)
        
        return self.loss(output_features, target_features)


def get_perceptual_loss(
    config: Optional[Config] = None,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    **kwargs
) -> PerceptualLoss:
    if config is not None:
        loss_config = config.loss
        params = {
            'feature_layer': loss_config.content_layer,
            'device': device
        }
        params.update(kwargs)
    else:
        params = kwargs
        params.setdefault('feature_layer', 'relu4_4')
        params.setdefault('device', device)
    
    feature_extractor = VGGFeatureExtractor(
        feature_layer=params.pop('feature_layer'),
        device=params.pop('device')
    )
    
    return PerceptualLoss(feature_extractor=feature_extractor, **params)
