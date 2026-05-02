import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import inception_v3
from torchvision.models.inception import Inception_V3_Weights
import numpy as np
from scipy import linalg
from typing import Optional, List, Tuple, Dict
from tqdm import tqdm

from config import Config


class InceptionFeatureExtractor(nn.Module):
    def __init__(
        self,
        output_layer: int = 2048,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        super(InceptionFeatureExtractor, self).__init__()
        
        self.device = torch.device(device)
        self.output_layer = output_layer
        
        self.inception = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
        
        if output_layer == 2048:
            self.feature_extractor = nn.Sequential(*list(self.inception.children())[:-1])
        elif output_layer == 768:
            self.feature_extractor = nn.Sequential(*list(self.inception.children())[:-3])
        else:
            raise ValueError(f"Unsupported output layer: {output_layer}")
        
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        
        self.to(self.device)
        self.eval()
    
    def preprocess(self, images: torch.Tensor) -> torch.Tensor:
        images = F.interpolate(
            images,
            size=(299, 299),
            mode='bilinear',
            align_corners=False
        )
        
        images = self._normalize_to_range(images, target_range='[-1,1]')
        
        return images
    
    def _normalize_to_range(
        self,
        images: torch.Tensor,
        target_range: str = '[-1,1]'
    ) -> torch.Tensor:
        img_min = images.min()
        img_max = images.max()
        
        is_neg_one_to_one = (img_min >= -1.01) and (img_max <= 1.01) and (img_min < -0.5)
        is_zero_to_one = (img_min >= -0.01) and (img_max <= 1.01)
        
        if target_range == '[-1,1]':
            if is_neg_one_to_one:
                return images.clamp(-1, 1)
            elif is_zero_to_one:
                return images * 2 - 1
            else:
                images_normalized = (images - img_min) / (img_max - img_min + 1e-8)
                return images_normalized * 2 - 1
        elif target_range == '[0,1]':
            if is_zero_to_one:
                return images.clamp(0, 1)
            elif is_neg_one_to_one:
                return (images + 1) / 2
            else:
                return (images - img_min) / (img_max - img_min + 1e-8)
        else:
            return images
    
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        images = self.preprocess(images)
        
        features = self.feature_extractor(images)
        
        if features.dim() == 4:
            features = F.adaptive_avg_pool2d(features, (1, 1))
            features = features.view(features.size(0), -1)
        
        return features


def calculate_activation_statistics(
    images: torch.Tensor,
    feature_extractor: InceptionFeatureExtractor
) -> Tuple[np.ndarray, np.ndarray]:
    features = feature_extractor(images)
    features_np = features.cpu().numpy()
    
    mu = np.mean(features_np, axis=0)
    sigma = np.cov(features_np, rowvar=False)
    
    return mu, sigma


def _is_positive_semi_definite(matrix: np.ndarray, tol: float = 1e-8) -> bool:
    try:
        eigenvalues = np.linalg.eigvalsh(matrix)
        return np.all(eigenvalues >= -tol)
    except Exception:
        return False


def _make_positive_semi_definite(
    matrix: np.ndarray,
    eps: float = 1e-6,
    max_iter: int = 10
) -> np.ndarray:
    for i in range(max_iter):
        if _is_positive_semi_definite(matrix):
            return matrix
        
        current_eps = eps * (10 ** i)
        offset = np.eye(matrix.shape[0]) * current_eps
        matrix = matrix + offset
    
    return matrix


def calculate_frechet_distance(
    mu1: np.ndarray,
    sigma1: np.ndarray,
    mu2: np.ndarray,
    sigma2: np.ndarray,
    eps: float = 1e-6
) -> float:
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)
    
    assert mu1.shape == mu2.shape, \
        f'Training and test mean vectors have different lengths: {mu1.shape} vs {mu2.shape}'
    assert sigma1.shape == sigma2.shape, \
        f'Training and test covariances have different dimensions: {sigma1.shape} vs {sigma2.shape}'
    
    diff = mu1 - mu2
    
    sigma1 = _make_positive_semi_definite(sigma1, eps)
    sigma2 = _make_positive_semi_definite(sigma2, eps)
    
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        sigma1_perturbed = sigma1 + offset
        sigma2_perturbed = sigma2 + offset
        covmean, _ = linalg.sqrtm(sigma1_perturbed.dot(sigma2_perturbed), disp=False)
        
        if not np.isfinite(covmean).all():
            for i in range(5):
                current_eps = eps * (10 ** (i + 1))
                offset = np.eye(sigma1.shape[0]) * current_eps
                sigma1_perturbed = sigma1 + offset
                sigma2_perturbed = sigma2 + offset
                covmean, _ = linalg.sqrtm(sigma1_perturbed.dot(sigma2_perturbed), disp=False)
                if np.isfinite(covmean).all():
                    break
    
    if np.iscomplexobj(covmean):
        max_imag = np.max(np.abs(covmean.imag))
        if max_imag > 1e-3:
            import warnings
            warnings.warn(
                f'FID calculation produced large imaginary component: {max_imag}. '
                f'Taking real part.'
            )
        covmean = covmean.real
    
    tr_covmean = np.trace(covmean)
    
    fid = (diff.dot(diff) +
           np.trace(sigma1) +
           np.trace(sigma2) -
           2 * tr_covmean)
    
    return float(fid)


class FIDCalculator:
    def __init__(
        self,
        output_layer: int = 2048,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        num_samples: int = 1000,
        batch_size: int = 16
    ):
        self.device = torch.device(device)
        self.feature_extractor = InceptionFeatureExtractor(
            output_layer=output_layer,
            device=device
        )
        self.num_samples = num_samples
        self.batch_size = batch_size
        
        self.real_mu = None
        self.real_sigma = None
    
    def compute_real_statistics(
        self,
        dataloader,
        max_samples: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        if max_samples is None:
            max_samples = self.num_samples
        
        all_features = []
        total_samples = 0
        
        pbar = tqdm(dataloader, desc="Computing FID real statistics")
        
        with torch.no_grad():
            for batch_idx, (_, real_images) in enumerate(pbar):
                real_images = real_images.to(self.device)
                
                features = self.feature_extractor(real_images)
                all_features.append(features.cpu().numpy())
                
                total_samples += real_images.size(0)
                pbar.set_postfix({'samples': total_samples})
                
                if total_samples >= max_samples:
                    break
        
        all_features = np.concatenate(all_features, axis=0)
        all_features = all_features[:max_samples]
        
        self.real_mu = np.mean(all_features, axis=0)
        self.real_sigma = np.cov(all_features, rowvar=False)
        
        return self.real_mu, self.real_sigma
    
    def compute_fake_statistics(
        self,
        generator,
        dataloader,
        max_samples: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        if max_samples is None:
            max_samples = self.num_samples
        
        generator.eval()
        
        all_features = []
        total_samples = 0
        
        pbar = tqdm(dataloader, desc="Computing FID fake statistics")
        
        with torch.no_grad():
            for batch_idx, (lr_images, _) in enumerate(pbar):
                lr_images = lr_images.to(self.device)
                
                fake_images = generator(lr_images)
                
                features = self.feature_extractor(fake_images)
                all_features.append(features.cpu().numpy())
                
                total_samples += fake_images.size(0)
                pbar.set_postfix({'samples': total_samples})
                
                if total_samples >= max_samples:
                    break
        
        all_features = np.concatenate(all_features, axis=0)
        all_features = all_features[:max_samples]
        
        fake_mu = np.mean(all_features, axis=0)
        fake_sigma = np.cov(all_features, rowvar=False)
        
        return fake_mu, fake_sigma
    
    def calculate_fid(
        self,
        fake_mu: np.ndarray,
        fake_sigma: np.ndarray,
        real_mu: Optional[np.ndarray] = None,
        real_sigma: Optional[np.ndarray] = None
    ) -> float:
        if real_mu is None:
            real_mu = self.real_mu
        if real_sigma is None:
            real_sigma = self.real_sigma
        
        if real_mu is None or real_sigma is None:
            raise ValueError("Real statistics not computed. Call compute_real_statistics first.")
        
        fid = calculate_frechet_distance(
            real_mu, real_sigma,
            fake_mu, fake_sigma
        )
        
        return fid
    
    def evaluate(
        self,
        generator,
        dataloader,
        max_samples: Optional[int] = None
    ) -> Dict[str, float]:
        if self.real_mu is None or self.real_sigma is None:
            self.compute_real_statistics(dataloader, max_samples)
        
        fake_mu, fake_sigma = self.compute_fake_statistics(generator, dataloader, max_samples)
        
        fid = self.calculate_fid(fake_mu, fake_sigma)
        
        return {'fid': fid}
    
    def evaluate_with_generator(
        self,
        sr_func,
        dataloader,
        max_samples: Optional[int] = None
    ) -> Dict[str, float]:
        if max_samples is None:
            max_samples = self.num_samples
        
        all_features = []
        total_samples = 0
        
        pbar = tqdm(dataloader, desc="Computing FID fake statistics")
        
        with torch.no_grad():
            for batch_idx, (lr_images, _) in enumerate(pbar):
                lr_images = lr_images.to(self.device)
                
                fake_images = sr_func(lr_images)
                
                features = self.feature_extractor(fake_images)
                all_features.append(features.cpu().numpy())
                
                total_samples += fake_images.size(0)
                pbar.set_postfix({'samples': total_samples})
                
                if total_samples >= max_samples:
                    break
        
        all_features = np.concatenate(all_features, axis=0)
        all_features = all_features[:max_samples]
        
        fake_mu = np.mean(all_features, axis=0)
        fake_sigma = np.cov(all_features, rowvar=False)
        
        if self.real_mu is None or self.real_sigma is None:
            return {'fid': -1.0}
        
        fid = self.calculate_fid(fake_mu, fake_sigma)
        
        return {'fid': fid}


def get_fid_calculator(
    config: Optional[Config] = None,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    **kwargs
) -> FIDCalculator:
    if config is not None:
        evaluation_config = getattr(config, 'evaluation', None)
        eval_config = getattr(evaluation_config, 'fid', None) if evaluation_config else None
        
        if eval_config is None:
            params = {}
        else:
            params = {
                'output_layer': getattr(eval_config, 'inception_layer', 2048),
                'num_samples': getattr(eval_config, 'num_samples', 1000),
                'batch_size': getattr(eval_config, 'batch_size', 16)
            }
        
        params.update(kwargs)
        params['device'] = device
    else:
        params = kwargs
        params.setdefault('device', device)
        params.setdefault('output_layer', 2048)
        params.setdefault('num_samples', 1000)
        params.setdefault('batch_size', 16)
    
    return FIDCalculator(**params)
