import torch
from torch.utils.data import DataLoader
from typing import Optional, Dict, Tuple

from .dataset import get_dataset
from .transforms import get_transforms, get_test_transforms
from config import Config


def get_dataloader(
    dataset,
    batch_size: int = 16,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
    **kwargs
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=shuffle,
        **kwargs
    )


def get_data_loaders(
    config: Config
) -> Tuple[DataLoader, Optional[DataLoader], Optional[DataLoader]]:
    data_config = config.data
    
    train_transform = get_transforms(
        image_size=data_config.image_size
    )
    
    test_transform = get_test_transforms(
        image_size=data_config.image_size
    )
    
    lr_mode = getattr(data_config, 'lr_mode', 'simulated')
    lr_data_dir = getattr(data_config, 'lr_data_dir', None)
    
    train_dataset = get_dataset(
        data_dir=data_config.data_dir,
        image_size=data_config.image_size,
        scale_factor=data_config.scale_factor,
        transform=train_transform,
        train=True,
        train_split=data_config.train_split,
        val_split=data_config.val_split,
        lr_mode=lr_mode,
        lr_data_dir=lr_data_dir
    )
    
    val_dataset = get_dataset(
        data_dir=data_config.data_dir,
        image_size=data_config.image_size,
        scale_factor=data_config.scale_factor,
        transform=test_transform,
        train=False,
        train_split=data_config.train_split,
        val_split=data_config.val_split,
        lr_mode=lr_mode,
        lr_data_dir=lr_data_dir
    )
    
    train_loader = get_dataloader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=data_config.num_workers,
        pin_memory=data_config.pin_memory
    )
    
    val_loader = None
    if len(val_dataset) > 0:
        val_loader = get_dataloader(
            val_dataset,
            batch_size=config.training.batch_size,
            shuffle=False,
            num_workers=data_config.num_workers,
            pin_memory=data_config.pin_memory
        )
    
    test_loader = None
    
    return train_loader, val_loader, test_loader
