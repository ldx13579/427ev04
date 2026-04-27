import os
import random
from pathlib import Path
from typing import Optional, Callable, Tuple

import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np


class CelebADataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        image_size: int = 256,
        scale_factor: int = 4,
        transform: Optional[Callable] = None,
        train: bool = True,
        train_split: float = 0.8,
        val_split: float = 0.1,
        seed: int = 42
    ):
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        self.scale_factor = scale_factor
        self.transform = transform
        self.train = train
        self.train_split = train_split
        self.val_split = val_split
        self.seed = seed
        
        self.lr_size = image_size // scale_factor
        self.image_paths = self._load_image_paths()
        self._split_dataset()
    
    def _load_image_paths(self) -> list:
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        image_paths = []
        
        if self.data_dir.exists():
            for file_path in self.data_dir.iterdir():
                if file_path.suffix.lower() in image_extensions:
                    image_paths.append(file_path)
        
        image_paths.sort()
        return image_paths
    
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
        img_path = self.image_paths[actual_idx]
        
        hr_image = Image.open(img_path).convert('RGB')
        
        if self.transform is not None:
            hr_image = self.transform(hr_image)
        
        lr_image = self._downsample(hr_image)
        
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
    **kwargs
) -> CelebADataset:
    return CelebADataset(
        data_dir=data_dir,
        image_size=image_size,
        scale_factor=scale_factor,
        transform=transform,
        train=train,
        **kwargs
    )
