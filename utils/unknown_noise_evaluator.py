import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List, Tuple, Callable
from dataclasses import dataclass
import numpy as np
from tqdm import tqdm

from config import Config
from utils.metrics import calculate_metrics, MetricTracker
from utils.fid import FIDCalculator, get_fid_calculator


@dataclass
class UnknownNoiseEvalResult:
    noise_level: float
    scale_factor: float
    psnr: float
    ssim: float
    fid: Optional[float] = None
    perceptual_loss: Optional[float] = None


class UnknownNoiseEvaluator:
    def __init__(
        self,
        device: str = None,
        fid_calculator: Optional[FIDCalculator] = None,
        perceptual_model: Optional[nn.Module] = None
    ):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        
        self.fid_calculator = fid_calculator
        self.perceptual_model = perceptual_model
        
        self.metric_tracker = MetricTracker()
    
    def add_noise(
        self,
        images: torch.Tensor,
        noise_level: float,
        noise_type: str = 'gaussian'
    ) -> torch.Tensor:
        if noise_type == 'gaussian':
            noise = torch.randn_like(images) * noise_level
            return torch.clamp(images + noise, -1.0, 1.0)
        elif noise_type == 'poisson':
            rate = torch.clamp((images + 1) / 2, 0.0, 1.0)
            noisy = torch.poisson(rate * noise_level) / (noise_level + 1e-8)
            noisy = noisy * 2 - 1
            return torch.clamp(noisy, -1.0, 1.0)
        elif noise_type == 'salt_pepper':
            mask = torch.rand_like(images)
            salt_mask = mask < (noise_level / 2)
            pepper_mask = (mask >= (noise_level / 2)) & (mask < noise_level)
            noisy = images.clone()
            noisy[salt_mask] = 1.0
            noisy[pepper_mask] = -1.0
            return noisy
        else:
            raise ValueError(f"Unknown noise type: {noise_type}")
    
    def apply_degradation(
        self,
        hr_images: torch.Tensor,
        scale_factor: float,
        noise_level: float = 0.0,
        blur_kernel_size: int = 7,
        blur_sigma: float = 1.6
    ) -> torch.Tensor:
        b, c, h, w = hr_images.shape
        
        if blur_kernel_size > 1:
            kernel = self._create_gaussian_kernel(blur_kernel_size, blur_sigma)
            kernel = kernel.to(self.device)
            kernel = kernel.expand(c, 1, blur_kernel_size, blur_kernel_size)
            
            padding = blur_kernel_size // 2
            blurred = F.conv2d(hr_images, kernel, padding=padding, groups=c)
        else:
            blurred = hr_images
        
        lr_size = (int(h / scale_factor), int(w / scale_factor))
        lr_images = F.interpolate(
            blurred,
            size=lr_size,
            mode='bicubic',
            align_corners=False
        )
        
        if noise_level > 0:
            lr_images = self.add_noise(lr_images, noise_level)
        
        return lr_images
    
    def _create_gaussian_kernel(
        self,
        kernel_size: int,
        sigma: float
    ) -> torch.Tensor:
        x = torch.arange(kernel_size) - kernel_size // 2
        y = x.view(-1, 1)
        xy_grid = x**2 + y**2
        
        kernel = torch.exp(-xy_grid / (2 * sigma**2))
        kernel = kernel / kernel.sum()
        
        return kernel.view(1, 1, kernel_size, kernel_size)
    
    def evaluate_single(
        self,
        sr_func: Callable,
        hr_images: torch.Tensor,
        scale_factor: float,
        noise_level: float = 0.0,
        lr_images: Optional[torch.Tensor] = None,
        calculate_fid: bool = False
    ) -> UnknownNoiseEvalResult:
        hr_images = hr_images.to(self.device)
        
        if lr_images is None:
            lr_images = self.apply_degradation(
                hr_images,
                scale_factor=scale_factor,
                noise_level=noise_level
            )
        else:
            lr_images = lr_images.to(self.device)
        
        with torch.no_grad():
            sr_images = sr_func(lr_images, scale_factor)
        
        metrics = calculate_metrics(sr_images, hr_images)
        
        perceptual_loss_val = None
        if self.perceptual_model is not None:
            with torch.no_grad():
                sr_features = self.perceptual_model(sr_images)
                hr_features = self.perceptual_model(hr_images)
                perceptual_loss_val = F.mse_loss(sr_features, hr_features).item()
        
        fid_val = None
        if calculate_fid and self.fid_calculator is not None:
            with torch.no_grad():
                sr_features = self.fid_calculator.feature_extractor(sr_images)
                hr_features = self.fid_calculator.feature_extractor(hr_images)
                
                sr_np = sr_features.cpu().numpy()
                hr_np = hr_features.cpu().numpy()
                
                sr_mu = np.mean(sr_np, axis=0)
                sr_sigma = np.cov(sr_np, rowvar=False)
                hr_mu = np.mean(hr_np, axis=0)
                hr_sigma = np.cov(hr_np, rowvar=False)
                
                from utils.fid import calculate_frechet_distance
                fid_val = calculate_frechet_distance(hr_mu, hr_sigma, sr_mu, sr_sigma)
        
        return UnknownNoiseEvalResult(
            noise_level=noise_level,
            scale_factor=scale_factor,
            psnr=metrics['psnr'],
            ssim=metrics['ssim'],
            fid=fid_val,
            perceptual_loss=perceptual_loss_val
        )
    
    def evaluate_batch(
        self,
        sr_func: Callable,
        dataloader,
        scale_factor: float,
        noise_level: float = 0.0,
        calculate_fid: bool = False,
        max_samples: Optional[int] = None
    ) -> Dict[str, float]:
        self.metric_tracker.reset()
        
        all_psnr = []
        all_ssim = []
        all_fid = []
        total_samples = 0
        
        pbar = tqdm(
            dataloader,
            desc=f"Evaluating (scale={scale_factor}, noise={noise_level})"
        )
        
        with torch.no_grad():
            for batch_idx, (lr_images, hr_images) in enumerate(pbar):
                if max_samples is not None and total_samples >= max_samples:
                    break
                
                hr_images = hr_images.to(self.device)
                lr_images = lr_images.to(self.device)
                
                if noise_level > 0:
                    lr_images = self.add_noise(lr_images, noise_level)
                
                sr_images = sr_func(lr_images, scale_factor)
                
                for i in range(sr_images.size(0)):
                    metrics = calculate_metrics(
                        sr_images[i:i+1],
                        hr_images[i:i+1]
                    )
                    all_psnr.append(metrics['psnr'])
                    all_ssim.append(metrics['ssim'])
                    total_samples += 1
                
                pbar.set_postfix({
                    'PSNR': f"{np.mean(all_psnr):.4f}",
                    'SSIM': f"{np.mean(all_ssim):.4f}",
                    'samples': total_samples
                })
        
        results = {
            'psnr': float(np.mean(all_psnr)),
            'psnr_std': float(np.std(all_psnr)),
            'ssim': float(np.mean(all_ssim)),
            'ssim_std': float(np.std(all_ssim)),
            'scale_factor': scale_factor,
            'noise_level': noise_level,
            'num_samples': total_samples
        }
        
        if calculate_fid and self.fid_calculator is not None:
            def sr_func_wrapper(lr):
                return sr_func(lr, scale_factor)
            
            fid_result = self.fid_calculator.evaluate_with_generator(
                sr_func_wrapper,
                dataloader,
                max_samples=max_samples
            )
            results['fid'] = fid_result['fid']
        
        return results
    
    def evaluate_multiple_noise_levels(
        self,
        sr_func: Callable,
        dataloader,
        scale_factor: float,
        noise_levels: List[float],
        calculate_fid: bool = False,
        max_samples: Optional[int] = None
    ) -> List[Dict]:
        results = []
        
        for noise_level in noise_levels:
            result = self.evaluate_batch(
                sr_func,
                dataloader,
                scale_factor=scale_factor,
                noise_level=noise_level,
                calculate_fid=calculate_fid,
                max_samples=max_samples
            )
            results.append(result)
        
        return results
    
    def evaluate_multiple_scales(
        self,
        sr_func: Callable,
        dataloader,
        scale_factors: List[float],
        noise_level: float = 0.0,
        calculate_fid: bool = False,
        max_samples: Optional[int] = None
    ) -> List[Dict]:
        results = []
        
        for scale_factor in scale_factors:
            result = self.evaluate_batch(
                sr_func,
                dataloader,
                scale_factor=scale_factor,
                noise_level=noise_level,
                calculate_fid=calculate_fid,
                max_samples=max_samples
            )
            results.append(result)
        
        return results
    
    def evaluate_grid(
        self,
        sr_func: Callable,
        dataloader,
        scale_factors: List[float],
        noise_levels: List[float],
        calculate_fid: bool = False,
        max_samples: Optional[int] = None
    ) -> Dict:
        grid_results = {
            'scale_factors': scale_factors,
            'noise_levels': noise_levels,
            'results': []
        }
        
        for scale_factor in scale_factors:
            scale_results = []
            
            for noise_level in noise_levels:
                result = self.evaluate_batch(
                    sr_func,
                    dataloader,
                    scale_factor=scale_factor,
                    noise_level=noise_level,
                    calculate_fid=calculate_fid,
                    max_samples=max_samples
                )
                scale_results.append(result)
            
            grid_results['results'].append({
                'scale_factor': scale_factor,
                'noise_results': scale_results
            })
        
        return grid_results
    
    def compare_models(
        self,
        models: Dict[str, Callable],
        dataloader,
        scale_factors: List[float],
        noise_levels: List[float],
        calculate_fid: bool = False,
        max_samples: Optional[int] = None
    ) -> Dict:
        comparison = {
            'models': list(models.keys()),
            'scale_factors': scale_factors,
            'noise_levels': noise_levels,
            'results': {}
        }
        
        for model_name, sr_func in models.items():
            model_results = self.evaluate_grid(
                sr_func,
                dataloader,
                scale_factors,
                noise_levels,
                calculate_fid,
                max_samples
            )
            comparison['results'][model_name] = model_results
        
        return comparison


def get_unknown_noise_evaluator(
    config: Optional[Config] = None,
    device: str = None,
    **kwargs
) -> UnknownNoiseEvaluator:
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    fid_calculator = None
    perceptual_model = None
    
    if config is not None:
        eval_config = getattr(config, 'evaluation', None)
        fid_config = getattr(eval_config, 'fid', None) if eval_config else None
        use_fid = getattr(fid_config, 'use_fid', False) if fid_config else False
        
        if use_fid:
            fid_calculator = get_fid_calculator(config, device=device)
        
        loss_config = getattr(config, 'loss', None)
        if loss_config is not None:
            content_loss_type = getattr(loss_config, 'content_loss', 'vgg19')
            if content_loss_type == 'vgg19':
                from losses.perceptual_loss import get_perceptual_loss
                perceptual_loss = get_perceptual_loss(config, device=device)
                if hasattr(perceptual_loss, 'vgg'):
                    perceptual_model = perceptual_loss.vgg
    
    return UnknownNoiseEvaluator(
        device=device,
        fid_calculator=fid_calculator,
        perceptual_model=perceptual_model,
        **kwargs
    )
