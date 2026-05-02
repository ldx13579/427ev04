import torch
import torch.nn.functional as F
from typing import Dict, Tuple, Optional


def calculate_psnr(
    output: torch.Tensor,
    target: torch.Tensor,
    max_val: float = 1.0
) -> float:
    mse = F.mse_loss(output, target, reduction='mean')
    if mse == 0:
        return float('inf')
    
    psnr = 20 * torch.log10(max_val / torch.sqrt(mse))
    return psnr.item()


def calculate_ssim(
    output: torch.Tensor,
    target: torch.Tensor,
    max_val: float = 1.0,
    window_size: int = 11,
    k1: float = 0.01,
    k2: float = 0.03
) -> float:
    device = output.device
    C1 = (k1 * max_val) ** 2
    C2 = (k2 * max_val) ** 2
    
    window = _create_window(window_size, 3).to(device)
    
    mu1 = F.conv2d(output, window, padding=window_size//2, groups=3)
    mu2 = F.conv2d(target, window, padding=window_size//2, groups=3)
    
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = F.conv2d(output ** 2, window, padding=window_size//2, groups=3) - mu1_sq
    sigma2_sq = F.conv2d(target ** 2, window, padding=window_size//2, groups=3) - mu2_sq
    sigma12 = F.conv2d(output * target, window, padding=window_size//2, groups=3) - mu1_mu2
    
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    
    return ssim_map.mean().item()


def _create_window(window_size: int, channels: int) -> torch.Tensor:
    def gaussian(window_size, sigma):
        gauss = torch.tensor([
            torch.exp(torch.tensor(-(x - window_size//2)**2 / float(2 * sigma**2)))
            for x in range(window_size)
        ])
        return gauss / gauss.sum()
    
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channels, 1, window_size, window_size).contiguous()
    return window


def calculate_metrics(
    output: torch.Tensor,
    target: torch.Tensor,
    max_val: float = 1.0,
    denormalize: bool = True,
    mean: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    std: Tuple[float, float, float] = (0.5, 0.5, 0.5)
) -> Dict[str, float]:
    if denormalize:
        output = _denormalize_tensor(output, mean, std)
        target = _denormalize_tensor(target, mean, std)
    
    psnr = calculate_psnr(output, target, max_val)
    ssim = calculate_ssim(output, target, max_val)
    
    return {
        'psnr': psnr,
        'ssim': ssim
    }


def _denormalize_tensor(
    tensor: torch.Tensor,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float]
) -> torch.Tensor:
    mean_tensor = torch.tensor(mean, device=tensor.device).view(1, 3, 1, 1)
    std_tensor = torch.tensor(std, device=tensor.device).view(1, 3, 1, 1)
    
    tensor = tensor * std_tensor + mean_tensor
    tensor = torch.clamp(tensor, 0.0, 1.0)
    
    return tensor
