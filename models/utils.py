import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from typing import Optional, Dict, Any, Tuple

from config import Config


def weights_init(m: nn.Module) -> None:
    classname = m.__class__.__name__
    
    if classname.find('Conv') != -1:
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    
    elif classname.find('BatchNorm') != -1:
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)
    
    elif classname.find('Linear') != -1:
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


def get_optimizer(
    model: nn.Module,
    config: Config,
    **kwargs
) -> Optimizer:
    training_config = config.training
    
    optimizer_type = kwargs.get('optimizer_type', 'adam')
    
    if optimizer_type.lower() == 'adam':
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=training_config.learning_rate,
            betas=(training_config.beta1, training_config.beta2),
            weight_decay=training_config.weight_decay
        )
    elif optimizer_type.lower() == 'sgd':
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=training_config.learning_rate,
            momentum=0.9,
            weight_decay=training_config.weight_decay
        )
    else:
        raise ValueError(f"Unsupported optimizer type: {optimizer_type}")
    
    return optimizer


def get_scheduler(
    optimizer: Optimizer,
    config: Config,
    **kwargs
) -> _LRScheduler:
    training_config = config.training
    
    scheduler_type = kwargs.get('scheduler_type', getattr(training_config, 'scheduler_type', 'step'))
    
    if scheduler_type.lower() == 'step':
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=getattr(training_config, 'scheduler_step_size', 50),
            gamma=getattr(training_config, 'scheduler_gamma', 0.5)
        )
    elif scheduler_type.lower() == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=training_config.num_epochs
        )
    elif scheduler_type.lower() == 'reduce_on_plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=getattr(training_config, 'scheduler_mode', 'min'),
            factor=getattr(training_config, 'scheduler_factor', 0.5),
            patience=getattr(training_config, 'scheduler_patience', 10),
            threshold=getattr(training_config, 'scheduler_threshold', 1e-4),
            threshold_mode=getattr(training_config, 'scheduler_threshold_mode', 'rel'),
            cooldown=getattr(training_config, 'scheduler_cooldown', 0)
        )
    else:
        raise ValueError(f"Unsupported scheduler type: {scheduler_type}")
    
    return scheduler


def save_checkpoint(
    epoch: int,
    generator: nn.Module,
    discriminator: Optional[nn.Module],
    g_optimizer: Optimizer,
    d_optimizer: Optional[Optimizer],
    g_scheduler: Optional[_LRScheduler],
    d_scheduler: Optional[_LRScheduler],
    best_psnr: float,
    save_path: str,
    is_best: bool = False
) -> None:
    checkpoint = {
        'epoch': epoch,
        'generator_state_dict': generator.state_dict(),
        'g_optimizer_state_dict': g_optimizer.state_dict(),
        'best_psnr': best_psnr
    }
    
    if discriminator is not None:
        checkpoint['discriminator_state_dict'] = discriminator.state_dict()
    
    if d_optimizer is not None:
        checkpoint['d_optimizer_state_dict'] = d_optimizer.state_dict()
    
    if g_scheduler is not None:
        checkpoint['g_scheduler_state_dict'] = g_scheduler.state_dict()
    
    if d_scheduler is not None:
        checkpoint['d_scheduler_state_dict'] = d_scheduler.state_dict()
    
    torch.save(checkpoint, save_path)
    
    if is_best:
        best_path = save_path.replace('latest', 'best')
        torch.save(checkpoint, best_path)


def load_checkpoint(
    checkpoint_path: str,
    generator: nn.Module,
    discriminator: Optional[nn.Module] = None,
    g_optimizer: Optional[Optimizer] = None,
    d_optimizer: Optional[Optimizer] = None,
    g_scheduler: Optional[_LRScheduler] = None,
    d_scheduler: Optional[_LRScheduler] = None,
    device: str = 'cpu'
) -> Tuple[int, float]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    generator.load_state_dict(checkpoint['generator_state_dict'])
    
    if discriminator is not None and 'discriminator_state_dict' in checkpoint:
        discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
    
    if g_optimizer is not None and 'g_optimizer_state_dict' in checkpoint:
        g_optimizer.load_state_dict(checkpoint['g_optimizer_state_dict'])
    
    if d_optimizer is not None and 'd_optimizer_state_dict' in checkpoint:
        d_optimizer.load_state_dict(checkpoint['d_optimizer_state_dict'])
    
    if g_scheduler is not None and 'g_scheduler_state_dict' in checkpoint:
        g_scheduler.load_state_dict(checkpoint['g_scheduler_state_dict'])
    
    if d_scheduler is not None and 'd_scheduler_state_dict' in checkpoint:
        d_scheduler.load_state_dict(checkpoint['d_scheduler_state_dict'])
    
    epoch = checkpoint.get('epoch', 0)
    best_psnr = checkpoint.get('best_psnr', 0.0)
    
    return epoch, best_psnr
