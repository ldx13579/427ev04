import os
import random
from pathlib import Path
from typing import Optional, Callable, Tuple, List

import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np


class CelebADataset(Dataset):
    LR_MODES = ['simulated', 'real']
    
    def __init__(
        self,
        data_dir: str,
        image_size: int = 256,
        scale_factor: int = 4,
        transform: Optional[Callable] = None,
        train: bool = True,
        train_split: float = 0.8,
        val_split: float = 0.1,
        seed: int = 42,
        lr_mode: str = 'simulated',
        lr_data_dir: Optional[str] = None
    ):
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        self.scale_factor = scale_factor
        self.transform = transform
        self.train = train
        self.train_split = train_split
        self.val_split = val_split
        self.seed = seed
        
        if lr_mode not in self.LR_MODES:
            raise ValueError(f"lr_mode must be one of {self.LR_MODES}, got {lr_mode}")
        
        self.lr_mode = lr_mode
        self.lr_data_dir = Path(lr_data_dir) if lr_data_dir else None
        
        if self.lr_mode == 'real' and self.lr_data_dir is None:
            raise ValueError("lr_data_dir must be provided when lr_mode is 'real'")
        
        self.lr_size = image_size // scale_factor
        self.image_paths, self.lr_image_paths = self._load_image_paths()
        self._split_dataset()
    
    def _load_image_paths(self) -> Tuple[List[Path], Optional[List[Path]]]:
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        
        hr_image_paths = []
        lr_image_paths = []
        
        if self.data_dir.exists():
            for file_path in self.data_dir.iterdir():
                if file_path.suffix.lower() in image_extensions:
                    hr_image_paths.append(file_path)
        
        hr_image_paths.sort()
        
        if self.lr_mode == 'real' and self.lr_data_dir is not None:
            if self.lr_data_dir.exists():
                for file_path in self.lr_data_dir.iterdir():
                    if file_path.suffix.lower() in image_extensions:
                        lr_image_paths.append(file_path)
                
                lr_image_paths.sort()
                
                if len(hr_image_paths) != len(lr_image_paths):
                    raise ValueError(
                        f"Number of HR images ({len(hr_image_paths)}) does not match "
                        f"number of LR images ({len(lr_image_paths)})"
                    )
            else:
                raise ValueError(f"LR data directory not found: {self.lr_data_dir}")
        
        return hr_image_paths, lr_image_paths if self.lr_mode == 'real' else None
    
    def _split_dataset(self):
        random.seed(self.seed)
        shuffled_indices = list(range(len(self.image_paths)))
        random.shuffle(shuffled_indices)
        
        total = len(self.image_paths)
        train_end = int(total * self.train_split)
        val_end = train_end + int(total * self.val_split)
        
        if self.train:
            self.indices = shuffled_indices[:train_end]
        else:
            self.indices = shuffled_indices[train_end:val_end]
    
    def __len__(self) -> int:
        return len(self.indices)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        actual_idx = self.indices[idx]
        
        hr_img_path = self.image_paths[actual_idx]
        hr_image = Image.open(hr_img_path).convert('RGB')
        
        if self.transform is not None:
            hr_image = self.transform(hr_image)
        
        if self.lr_mode == 'simulated':
            lr_image = self._downsample(hr_image)
        else:
            lr_img_path = self.lr_image_paths[actual_idx]
            lr_image = Image.open(lr_img_path).convert('RGB')
            if self.transform is not None:
                lr_image = self.transform(lr_image)
        
        return lr_image, hr_image
    
    def _downsample(self, hr_image: torch.Tensor) -> torch.Tensor:
        import torch.nn.functional as F
        
        if isinstance(hr_image, torch.Tensor):
            if hr_image.dim() == 3:
                hr_image = hr_image.unsqueeze(0)
            
            lr_image = F.interpolate(
                hr_image, 
                size=(self.lr_size, self.lr_size), 
                mode='bicubic',
                align_corners=False
            )
            
            if lr_image.dim() == 4 and lr_image.shape[0] == 1:
                lr_image = lr_image.squeeze(0)
            
            return lr_image
        
        return hr_image.resize(
            (self.lr_size, self.lr_size), 
            Image.BICUBIC
        )


def get_dataset(
    data_dir: str,
    image_size: int = 256,
    scale_factor: int = 4,
    transform: Optional[Callable] = None,
    train: bool = True,
    lr_mode: str = 'simulated',
    lr_data_dir: Optional[str] = None,
    **kwargs
) -> CelebADataset:
    return CelebADataset(
        data_dir=data_dir,
        image_size=image_size,
        scale_factor=scale_factor,
        transform=transform,
        train=train,
        lr_mode=lr_mode,
        lr_data_dir=lr_data_dir,
        **kwargs
    )
