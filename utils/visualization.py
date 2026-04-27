import torch
import torchvision.transforms as transforms
from PIL import Image
from pathlib import Path
from typing import Optional, Tuple, List
import numpy as np


def denormalize(
    tensor: torch.Tensor,
    mean: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    std: Tuple[float, float, float] = (0.5, 0.5, 0.5)
) -> torch.Tensor:
    mean_tensor = torch.tensor(mean, device=tensor.device).view(1, 3, 1, 1)
    std_tensor = torch.tensor(std, device=tensor.device).view(1, 3, 1, 1)
    
    tensor = tensor * std_tensor + mean_tensor
    tensor = torch.clamp(tensor, 0.0, 1.0)
    
    return tensor


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    
    if tensor.min() < 0 or tensor.max() > 1:
        tensor = denormalize(tensor)
    
    tensor = tensor.cpu().detach()
    pil_image = transforms.ToPILImage()(tensor)
    
    return pil_image


def save_image(
    tensor: torch.Tensor,
    save_path: str,
    denormalize_flag: bool = True,
    mean: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    std: Tuple[float, float, float] = (0.5, 0.5, 0.5)
) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    if denormalize_flag:
        tensor = denormalize(tensor, mean, std)
    
    pil_image = tensor_to_pil(tensor)
    pil_image.save(save_path)


def save_comparison_images(
    lr_image: torch.Tensor,
    sr_image: torch.Tensor,
    hr_image: torch.Tensor,
    save_path: str,
    denormalize_flag: bool = True,
    mean: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    std: Tuple[float, float, float] = (0.5, 0.5, 0.5)
) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    if denormalize_flag:
        lr_image = denormalize(lr_image, mean, std)
        sr_image = denormalize(sr_image, mean, std)
        hr_image = denormalize(hr_image, mean, std)
    
    lr_pil = tensor_to_pil(lr_image)
    sr_pil = tensor_to_pil(sr_image)
    hr_pil = tensor_to_pil(hr_image)
    
    lr_size = lr_pil.size
    sr_size = sr_pil.size
    hr_size = hr_pil.size
    
    max_height = max(lr_size[1], sr_size[1], hr_size[1])
    total_width = lr_size[0] + sr_size[0] + hr_size[0] + 20
    
    comparison_image = Image.new('RGB', (total_width, max_height), (255, 255, 255))
    
    y_offset_lr = (max_height - lr_size[1]) // 2
    y_offset_sr = (max_height - sr_size[1]) // 2
    y_offset_hr = (max_height - hr_size[1]) // 2
    
    comparison_image.paste(lr_pil, (0, y_offset_lr))
    comparison_image.paste(sr_pil, (lr_size[0] + 10, y_offset_sr))
    comparison_image.paste(hr_pil, (lr_size[0] + sr_size[0] + 20, y_offset_hr))
    
    comparison_image.save(save_path)


def save_batch_comparisons(
    lr_images: torch.Tensor,
    sr_images: torch.Tensor,
    hr_images: torch.Tensor,
    save_dir: str,
    prefix: str = 'comparison',
    denormalize_flag: bool = True,
    mean: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    std: Tuple[float, float, float] = (0.5, 0.5, 0.5)
) -> List[str]:
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    saved_paths = []
    batch_size = lr_images.size(0)
    
    for i in range(batch_size):
        save_path = save_dir / f"{prefix}_{i:04d}.png"
        
        save_comparison_images(
            lr_images[i:i+1],
            sr_images[i:i+1],
            hr_images[i:i+1],
            str(save_path),
            denormalize_flag,
            mean,
            std
        )
        
        saved_paths.append(str(save_path))
    
    return saved_paths


def save_random_samples(
    lr_images: torch.Tensor,
    sr_images: torch.Tensor,
    hr_images: torch.Tensor,
    save_dir: str,
    prefix: str = 'comparison',
    num_samples: int = 2,
    random_sample: bool = True,
    start_idx: int = 0,
    denormalize_flag: bool = True,
    mean: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    std: Tuple[float, float, float] = (0.5, 0.5, 0.5)
) -> Tuple[List[str], List[int]]:
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    batch_size = lr_images.size(0)
    num_samples = min(num_samples, batch_size)
    
    if random_sample:
        import random
        indices = random.sample(range(batch_size), num_samples)
    else:
        indices = list(range(start_idx, min(start_idx + num_samples, batch_size)))
    
    saved_paths = []
    
    for global_idx, local_idx in enumerate(indices):
        save_path = save_dir / f"{prefix}_{global_idx:04d}_idx{local_idx}.png"
        
        save_comparison_images(
            lr_images[local_idx:local_idx+1],
            sr_images[local_idx:local_idx+1],
            hr_images[local_idx:local_idx+1],
            str(save_path),
            denormalize_flag,
            mean,
            std
        )
        
        saved_paths.append(str(save_path))
    
    return saved_paths, indices
