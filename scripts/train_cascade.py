import os
import sys
import argparse
from pathlib import Path
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import get_config, Config
from data import get_data_loaders
from models import (
    get_generator, 
    get_discriminator, 
    get_multiscale_discriminator,
    get_diffusion_unet,
    get_diffusion_sampler,
    get_reversible_degradation_net,
    get_srgan_diffusion_cascade,
    get_cascade_loss,
    weights_init, 
    get_optimizer, 
    get_scheduler, 
    save_checkpoint, 
    load_checkpoint
)
from losses import get_combined_loss
from utils import (
    get_logger, 
    MetricTracker, 
    calculate_metrics, 
    save_batch_comparisons, 
    save_random_samples,
    get_fid_calculator,
    FIDCalculator
)


@dataclass
class CascadeTrainingState:
    train_diffusion: bool = True
    train_generator: bool = True
    train_discriminator: bool = True
    current_phase: str = 'generator'


class SRGANDiffusionCascadeTrainer:
    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.logger = get_logger(
            'srgan_cascade_trainer',
            log_dir=config.logging.log_dir
        )
        
        self.logger.info(f"Using device: {self.device}")
        
        cascade_config = getattr(config, 'cascade', None)
        self.use_diffusion = getattr(cascade_config, 'use_diffusion', True) if cascade_config else True
        self.use_degradation_net = getattr(cascade_config, 'use_degradation_net', False) if cascade_config else False
        
        model_config = config.model
        disc_config = getattr(model_config, 'discriminator', None)
        self.use_multiscale = getattr(disc_config, 'use_multiscale', True) if disc_config else True
        
        self.logger.info(f"Using diffusion: {self.use_diffusion}")
        self.logger.info(f"Using degradation net: {self.use_degradation_net}")
        self.logger.info(f"Using multiscale discriminator: {self.use_multiscale}")
        
        self.training_state = CascadeTrainingState()
        
        self._build_model()
        self._build_data_loaders()
        self._build_loss()
        self._build_optimizer()
        self._build_scheduler()
        self._build_fid_calculator()
        
        self.scaler = GradScaler() if torch.cuda.is_available() else None
        
        self.start_epoch = 0
        self.best_psnr = 0.0
        self.best_fid = float('inf')
        
        if config.checkpoint.resume and config.checkpoint.resume_path:
            self._load_checkpoint()
        
        self.g_loss_tracker = MetricTracker()
        self.d_loss_tracker = MetricTracker()
        self.diffusion_loss_tracker = MetricTracker()
        self.metric_tracker = MetricTracker()
        self.fid_tracker = MetricTracker()
    
    def _build_model(self):
        self.logger.info("Building cascade model...")
        
        self.cascade = get_srgan_diffusion_cascade(self.config, device=str(self.device))
        
        self.generator = self.cascade.generator
        self.diffusion_unet = self.cascade.diffusion_unet
        self.diffusion_sampler = self.cascade.diffusion_sampler
        self.discriminator = self.cascade.discriminator
        self.degradation_net = self.cascade.degradation_net
        
        if self.generator is not None:
            self.generator.apply(weights_init)
        if self.diffusion_unet is not None:
            self.diffusion_unet.apply(weights_init)
        if self.discriminator is not None:
            self.discriminator.apply(weights_init)
        if self.degradation_net is not None:
            self.degradation_net.apply(weights_init)
        
        self.cascade.to(self.device)
        
        total_params = 0
        if self.generator is not None:
            total_params_g = sum(p.numel() for p in self.generator.parameters())
            total_params += total_params_g
            self.logger.info(f"Generator parameters: {total_params_g:,}")
        
        if self.diffusion_unet is not None:
            total_params_d = sum(p.numel() for p in self.diffusion_unet.parameters())
            total_params += total_params_d
            self.logger.info(f"Diffusion UNet parameters: {total_params_d:,}")
        
        if self.discriminator is not None:
            total_params_disc = sum(p.numel() for p in self.discriminator.parameters())
            total_params += total_params_disc
            self.logger.info(f"Discriminator parameters: {total_params_disc:,}")
        
        if self.degradation_net is not None:
            total_params_deg = sum(p.numel() for p in self.degradation_net.parameters())
            total_params += total_params_deg
            self.logger.info(f"Degradation net parameters: {total_params_deg:,}")
        
        self.logger.info(f"Total parameters: {total_params:,}")
    
    def _build_data_loaders(self):
        self.logger.info("Building data loaders...")
        
        self.train_loader, self.val_loader, self.test_loader = get_data_loaders(self.config)
        
        self.logger.info(f"Train samples: {len(self.train_loader.dataset)}")
        self.logger.info(f"Validation samples: {len(self.val_loader.dataset)}" if self.val_loader else "No validation set")
    
    def _build_loss(self):
        self.logger.info("Building loss functions...")
        
        self.cascade_loss = get_cascade_loss(self.config, device=str(self.device))
        self.combined_loss = get_combined_loss(self.config, device=str(self.device))
    
    def _build_optimizer(self):
        self.logger.info("Building optimizers...")
        
        self.optimizers = {}
        
        if self.generator is not None:
            self.g_optimizer = get_optimizer(self.generator, self.config)
            self.optimizers['generator'] = self.g_optimizer
        
        if self.diffusion_unet is not None:
            self.diffusion_optimizer = get_optimizer(self.diffusion_unet, self.config)
            self.optimizers['diffusion'] = self.diffusion_optimizer
        
        if self.discriminator is not None:
            self.d_optimizer = get_optimizer(self.discriminator, self.config)
            self.optimizers['discriminator'] = self.d_optimizer
        
        if self.degradation_net is not None:
            self.degradation_optimizer = get_optimizer(self.degradation_net, self.config)
            self.optimizers['degradation'] = self.degradation_optimizer
    
    def _build_scheduler(self):
        self.logger.info("Building learning rate schedulers...")
        
        self.schedulers = {}
        
        if self.generator is not None:
            self.g_scheduler = get_scheduler(self.g_optimizer, self.config)
            self.schedulers['generator'] = self.g_scheduler
        
        if self.diffusion_unet is not None:
            self.diffusion_scheduler = get_scheduler(self.diffusion_optimizer, self.config)
            self.schedulers['diffusion'] = self.diffusion_scheduler
        
        if self.discriminator is not None:
            self.d_scheduler = get_scheduler(self.d_optimizer, self.config)
            self.schedulers['discriminator'] = self.d_scheduler
        
        if self.degradation_net is not None:
            self.degradation_scheduler = get_scheduler(self.degradation_optimizer, self.config)
            self.schedulers['degradation'] = self.degradation_scheduler
    
    def _build_fid_calculator(self):
        eval_config = getattr(self.config, 'evaluation', None)
        fid_config = getattr(eval_config, 'fid', None) if eval_config else None
        use_fid = getattr(fid_config, 'use_fid', True) if fid_config else True
        
        if use_fid and self.val_loader is not None:
            self.logger.info("Building FID calculator...")
            self.fid_calculator = get_fid_calculator(self.config, device=str(self.device))
            
            self.logger.info("Precomputing real statistics for FID...")
            self.fid_calculator.compute_real_statistics(self.val_loader)
            self.logger.info("FID real statistics computed.")
        else:
            self.fid_calculator = None
            self.logger.info("FID calculation disabled.")
    
    def _load_checkpoint(self):
        self.logger.info(f"Loading checkpoint from: {self.config.checkpoint.resume_path}")
        
        extra_modules = {}
        if self.diffusion_unet is not None:
            extra_modules['diffusion_unet'] = self.diffusion_unet
        if self.degradation_net is not None:
            extra_modules['degradation_net'] = self.degradation_net
        
        self.start_epoch, self.best_psnr = load_checkpoint(
            self.config.checkpoint.resume_path,
            self.generator,
            self.discriminator,
            self.g_optimizer,
            self.d_optimizer,
            self.g_scheduler,
            self.d_scheduler,
            self.device,
            **extra_modules
        )
        
        self.logger.info(f"Resumed from epoch {self.start_epoch}, best PSNR: {self.best_psnr:.4f}")
    
    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        save_dir = Path(self.config.checkpoint.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        latest_path = save_dir / self.config.checkpoint.latest_model_name
        
        extra_modules = {}
        extra_optimizers = {}
        extra_schedulers = {}
        
        if self.diffusion_unet is not None:
            extra_modules['diffusion_unet'] = self.diffusion_unet
            extra_optimizers['diffusion_optimizer'] = self.diffusion_optimizer
            if hasattr(self, 'diffusion_scheduler'):
                extra_schedulers['diffusion_scheduler'] = self.diffusion_scheduler
        
        if self.degradation_net is not None:
            extra_modules['degradation_net'] = self.degradation_net
            extra_optimizers['degradation_optimizer'] = self.degradation_optimizer
            if hasattr(self, 'degradation_scheduler'):
                extra_schedulers['degradation_scheduler'] = self.degradation_scheduler
        
        save_checkpoint(
            epoch=epoch,
            generator=self.generator,
            discriminator=self.discriminator,
            g_optimizer=self.g_optimizer,
            d_optimizer=self.d_optimizer,
            g_scheduler=self.g_scheduler,
            d_scheduler=self.d_scheduler,
            best_psnr=self.best_psnr,
            save_path=str(latest_path),
            is_best=is_best,
            **extra_modules,
            **extra_optimizers,
            **extra_schedulers
        )
        
        self.logger.info(f"Checkpoint saved to: {latest_path}")
        
        if is_best:
            best_path = save_dir / self.config.checkpoint.best_model_name
            self.logger.info(f"Best model saved to: {best_path}")
    
    def _train_diffusion_step(self, lr_imgs: torch.Tensor, hr_imgs: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        if self.diffusion_unet is None or self.diffusion_sampler is None:
            return torch.tensor(0.0, device=self.device), {}
        
        batch_size = lr_imgs.shape[0]
        
        loss, predicted_noise = self.cascade_loss.compute_diffusion_loss(
            self.diffusion_unet,
            self.diffusion_sampler,
            hr_imgs,
            lr_imgs
        )
        
        loss_dict = {'diffusion': loss.item()}
        
        return loss, loss_dict
    
    def _train_srgan_step(
        self,
        lr_imgs: torch.Tensor,
        hr_imgs: torch.Tensor,
        train_discriminator: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict, Dict]:
        if self.scaler is not None:
            with autocast():
                if self.use_diffusion and self.diffusion_unet is not None and self.diffusion_sampler is not None:
                    cascade_output = self.cascade(lr_imgs, scale_factor=self.config.data.scale_factor)
                    sr_imgs = cascade_output.sr_image
                else:
                    if self.generator is not None:
                        sr_imgs = self.generator(lr_imgs)
                    else:
                        sr_imgs = F.interpolate(
                            lr_imgs,
                            size=(hr_imgs.shape[2], hr_imgs.shape[3]),
                            mode='bicubic',
                            align_corners=False
                        )
                
                if self.use_multiscale:
                    real_pred, _ = self.discriminator(hr_imgs)
                    fake_pred, _ = self.discriminator(sr_imgs.detach())
                else:
                    real_pred = self.discriminator(hr_imgs)
                    fake_pred = self.discriminator(sr_imgs.detach())
                
                d_loss, d_loss_real, d_loss_fake, d_loss_dict = self.cascade_loss.compute_discriminator_loss(
                    real_pred, fake_pred
                )
            
            if train_discriminator:
                self.d_optimizer.zero_grad()
                self.scaler.scale(d_loss).backward()
                self.scaler.step(self.d_optimizer)
                self.scaler.update()
            
            with autocast():
                if self.use_multiscale:
                    fake_pred_g, _ = self.discriminator(sr_imgs)
                else:
                    fake_pred_g = self.discriminator(sr_imgs)
                
                g_loss, g_loss_dict = self.cascade_loss.compute_sr_loss(
                    sr_imgs, hr_imgs, fake_pred_g
                )
            
            self.g_optimizer.zero_grad()
            self.scaler.scale(g_loss).backward()
            
            if self.config.training.gradient_clip_val > 0:
                self.scaler.unscale_(self.g_optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.generator.parameters(), 
                    self.config.training.gradient_clip_val
                )
            
            self.scaler.step(self.g_optimizer)
            self.scaler.update()
        
        else:
            if self.use_diffusion and self.diffusion_unet is not None and self.diffusion_sampler is not None:
                cascade_output = self.cascade(lr_imgs, scale_factor=self.config.data.scale_factor)
                sr_imgs = cascade_output.sr_image
            else:
                if self.generator is not None:
                    sr_imgs = self.generator(lr_imgs)
                else:
                    sr_imgs = F.interpolate(
                        lr_imgs,
                        size=(hr_imgs.shape[2], hr_imgs.shape[3]),
                        mode='bicubic',
                        align_corners=False
                    )
            
            if self.use_multiscale:
                real_pred, _ = self.discriminator(hr_imgs)
                fake_pred, _ = self.discriminator(sr_imgs.detach())
            else:
                real_pred = self.discriminator(hr_imgs)
                fake_pred = self.discriminator(sr_imgs.detach())
            
            d_loss, d_loss_real, d_loss_fake, d_loss_dict = self.cascade_loss.compute_discriminator_loss(
                real_pred, fake_pred
            )
            
            if train_discriminator:
                self.d_optimizer.zero_grad()
                d_loss.backward()
                self.d_optimizer.step()
            
            if self.use_multiscale:
                fake_pred_g, _ = self.discriminator(sr_imgs)
            else:
                fake_pred_g = self.discriminator(sr_imgs)
            
            g_loss, g_loss_dict = self.cascade_loss.compute_sr_loss(
                sr_imgs, hr_imgs, fake_pred_g
            )
            
            self.g_optimizer.zero_grad()
            g_loss.backward()
            
            if self.config.training.gradient_clip_val > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.generator.parameters(), 
                    self.config.training.gradient_clip_val
                )
            
            self.g_optimizer.step()
        
        return g_loss, d_loss, g_loss_dict, d_loss_dict
    
    def train_epoch(self, epoch: int):
        if self.generator is not None:
            self.generator.train()
        if self.diffusion_unet is not None:
            self.diffusion_unet.train()
        if self.discriminator is not None:
            self.discriminator.train()
        if self.degradation_net is not None:
            self.degradation_net.train()
        
        self.g_loss_tracker.reset()
        self.d_loss_tracker.reset()
        self.diffusion_loss_tracker.reset()
        
        pbar = tqdm(self.train_loader, desc=f"Train Epoch {epoch+1}/{self.config.training.num_epochs}")
        
        for batch_idx, (lr_imgs, hr_imgs) in enumerate(pbar):
            lr_imgs = lr_imgs.to(self.device)
            hr_imgs = hr_imgs.to(self.device)
            
            batch_size = lr_imgs.size(0)
            
            if self.use_diffusion and self.diffusion_unet is not None:
                diffusion_loss, diffusion_loss_dict = self._train_diffusion_step(lr_imgs, hr_imgs)
                
                if self.diffusion_optimizer is not None:
                    self.diffusion_optimizer.zero_grad()
                    if self.scaler is not None:
                        self.scaler.scale(diffusion_loss).backward()
                        self.scaler.step(self.diffusion_optimizer)
                        self.scaler.update()
                    else:
                        diffusion_loss.backward()
                        self.diffusion_optimizer.step()
                
                self.diffusion_loss_tracker.update(diffusion_loss_dict, batch_size)
            
            if self.discriminator is not None:
                g_loss, d_loss, g_loss_dict, d_loss_dict = self._train_srgan_step(lr_imgs, hr_imgs)
                
                self.g_loss_tracker.update(g_loss_dict, batch_size)
                self.d_loss_tracker.update(d_loss_dict, batch_size)
                
                if batch_idx % self.config.training.log_interval == 0:
                    postfix = {
                        'G_Loss': f"{self.g_loss_tracker.metrics['total'].avg:.4f}",
                        'D_Loss': f"{self.d_loss_tracker.metrics['avg'].avg:.4f}"
                    }
                    if self.use_diffusion:
                        postfix['Diff_Loss'] = f"{self.diffusion_loss_tracker.metrics['diffusion'].avg:.6f}"
                    
                    pbar.set_postfix(postfix)
        
        if self.use_diffusion:
            self.logger.info(f"Train Epoch {epoch+1} - Diffusion Loss: {self.diffusion_loss_tracker}")
        self.logger.info(f"Train Epoch {epoch+1} - G Loss: {self.g_loss_tracker}")
        self.logger.info(f"Train Epoch {epoch+1} - D Loss: {self.d_loss_tracker}")
    
    def validate(self, epoch: int):
        if self.val_loader is None or len(self.val_loader) == 0:
            self.logger.warning(f"Validation Epoch {epoch+1} - No validation dataset available, skipping validation")
            return None
        
        if self.generator is not None:
            self.generator.eval()
        if self.diffusion_unet is not None:
            self.diffusion_unet.eval()
        if self.discriminator is not None:
            self.discriminator.eval()
        
        self.metric_tracker.reset()
        
        eval_config = self.config.evaluation
        val_save_samples = getattr(eval_config, 'val_save_samples', 8)
        val_save_random = getattr(eval_config, 'val_save_random', True)
        val_save_per_batch = getattr(eval_config, 'val_save_per_batch', 2)
        
        total_saved = 0
        
        pbar = tqdm(self.val_loader, desc=f"Validate Epoch {epoch+1}")
        
        with torch.no_grad():
            for batch_idx, (lr_imgs, hr_imgs) in enumerate(pbar):
                lr_imgs = lr_imgs.to(self.device)
                hr_imgs = hr_imgs.to(self.device)
                
                batch_size = lr_imgs.size(0)
                
                if self.use_diffusion and self.diffusion_unet is not None and self.diffusion_sampler is not None:
                    cascade_output = self.cascade(lr_imgs, scale_factor=self.config.data.scale_factor)
                    sr_imgs = cascade_output.sr_image
                else:
                    if self.generator is not None:
                        sr_imgs = self.generator(lr_imgs)
                    else:
                        sr_imgs = F.interpolate(
                            lr_imgs,
                            size=(hr_imgs.shape[2], hr_imgs.shape[3]),
                            mode='bicubic',
                            align_corners=False
                        )
                
                metrics = calculate_metrics(sr_imgs, hr_imgs)
                self.metric_tracker.update(metrics, batch_size)
                
                pbar.set_postfix({
                    'PSNR': f"{self.metric_tracker.metrics['psnr'].avg:.4f}",
                    'SSIM': f"{self.metric_tracker.metrics['ssim'].avg:.4f}"
                })
                
                if eval_config.save_results and total_saved < val_save_samples:
                    remaining = val_save_samples - total_saved
                    num_to_save = min(val_save_per_batch, remaining, batch_size)
                    
                    if num_to_save > 0:
                        save_random_samples(
                            lr_imgs, sr_imgs, hr_imgs,
                            save_dir=os.path.join(eval_config.result_dir, f'epoch_{epoch+1}'),
                            prefix=f'val_batch{batch_idx}',
                            num_samples=num_to_save,
                            random_sample=val_save_random
                        )
                        total_saved += num_to_save
        
        avg_metrics = self.metric_tracker.get_averages()
        self.logger.info(f"Validation Epoch {epoch+1} - Metrics: {self.metric_tracker}")
        self.logger.info(f"Validation Epoch {epoch+1} - Saved {total_saved} sample images")
        
        if self.fid_calculator is not None:
            self.logger.info(f"Validation Epoch {epoch+1} - Computing FID...")
            
            def sr_func(lr):
                with torch.no_grad():
                    if self.use_diffusion and self.diffusion_unet is not None and self.diffusion_sampler is not None:
                        output = self.cascade(lr, scale_factor=self.config.data.scale_factor)
                        return output.sr_image
                    else:
                        if self.generator is not None:
                            return self.generator(lr)
                        else:
                            return F.interpolate(
                                lr,
                                size=(lr.shape[2] * self.config.data.scale_factor, lr.shape[3] * self.config.data.scale_factor),
                                mode='bicubic',
                                align_corners=False
                            )
            
            fid_metrics = self.fid_calculator.evaluate_with_generator(
                sr_func,
                self.val_loader
            )
            avg_metrics.update(fid_metrics)
            self.fid_tracker.update(fid_metrics, 1)
            self.logger.info(f"Validation Epoch {epoch+1} - FID: {fid_metrics['fid']:.4f}")
        
        return avg_metrics
    
    def _step_schedulers(self, metrics: Optional[Dict] = None):
        training_config = self.config.training
        scheduler_type = getattr(training_config, 'scheduler_type', 'step')
        
        if scheduler_type.lower() == 'reduce_on_plateau':
            if metrics is not None:
                scheduler_mode = getattr(training_config, 'scheduler_mode', 'min')
                
                if 'fid' in metrics and scheduler_mode == 'min':
                    metric_value = metrics['fid']
                elif 'psnr' in metrics:
                    if scheduler_mode == 'min':
                        metric_value = 100.0 - metrics['psnr']
                    else:
                        metric_value = metrics['psnr']
                else:
                    metric_value = 0.0
                
                for name, scheduler in self.schedulers.items():
                    if hasattr(scheduler, 'step'):
                        scheduler.step(metric_value)
                
                self.logger.info(
                    f"Learning rate schedulers updated (ReduceLROnPlateau) "
                    f"with PSNR: {metrics.get('psnr', 'N/A'):.4f}, "
                    f"FID: {metrics.get('fid', 'N/A')}"
                )
            else:
                self.logger.warning(
                    "ReduceLROnPlateau scheduler requires validation metrics, "
                    "but no validation was performed. Skipping scheduler step."
                )
        else:
            for name, scheduler in self.schedulers.items():
                if hasattr(scheduler, 'step'):
                    scheduler.step()
            
            self.logger.info("Learning rate schedulers updated")
    
    def train(self):
        self.logger.info("Starting cascade training...")
        
        training_config = self.config.training
        scheduler_type = getattr(training_config, 'scheduler_type', 'step')
        
        self.logger.info(f"Using scheduler type: {scheduler_type}")
        
        for epoch in range(self.start_epoch, self.config.training.num_epochs):
            self.train_epoch(epoch)
            
            metrics = None
            if (epoch + 1) % self.config.training.val_interval == 0:
                metrics = self.validate(epoch)
                
                if metrics is not None:
                    current_psnr = metrics['psnr']
                    if current_psnr > self.best_psnr:
                        self.best_psnr = current_psnr
                        self._save_checkpoint(epoch + 1, is_best=True)
                    
                    if 'fid' in metrics:
                        current_fid = metrics['fid']
                        if current_fid < self.best_fid:
                            self.best_fid = current_fid
            
            self._step_schedulers(metrics)
            
            if (epoch + 1) % self.config.training.save_interval == 0:
                self._save_checkpoint(epoch + 1, is_best=False)
        
        self.logger.info(f"Training completed. Best PSNR: {self.best_psnr:.4f}")
        if self.best_fid != float('inf'):
            self.logger.info(f"Training completed. Best FID: {self.best_fid:.4f}")


def main():
    parser = argparse.ArgumentParser(description='SRGAN-Diffusion Cascade Training')
    parser.add_argument('--config', type=str, default=None, help='Path to config file')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    parser.add_argument('--epochs', type=int, default=None, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=None, help='Batch size')
    parser.add_argument('--lr', type=float, default=None, help='Learning rate')
    parser.add_argument('--no_multiscale', action='store_true', help='Disable multiscale discriminator')
    parser.add_argument('--no_fid', action='store_true', help='Disable FID calculation')
    parser.add_argument('--no_diffusion', action='store_true', help='Disable diffusion module')
    
    args = parser.parse_args()
    
    config = get_config(args.config)
    
    updates = {}
    if args.resume:
        updates['checkpoint'] = {'resume': True, 'resume_path': args.resume}
    if args.epochs:
        updates['training'] = {'num_epochs': args.epochs}
    if args.batch_size:
        if 'training' not in updates:
            updates['training'] = {}
        updates['training']['batch_size'] = args.batch_size
    if args.lr:
        if 'training' not in updates:
            updates['training'] = {}
        updates['training']['learning_rate'] = args.lr
    if args.no_multiscale:
        if 'model' not in updates:
            updates['model'] = {}
        if 'discriminator' not in updates['model']:
            updates['model']['discriminator'] = {}
        updates['model']['discriminator']['use_multiscale'] = False
    if args.no_fid:
        if 'evaluation' not in updates:
            updates['evaluation'] = {}
        if 'fid' not in updates['evaluation']:
            updates['evaluation']['fid'] = {}
        updates['evaluation']['fid']['use_fid'] = False
    if args.no_diffusion:
        if 'cascade' not in updates:
            updates['cascade'] = {}
        updates['cascade']['use_diffusion'] = False
    
    if updates:
        from config import update_config
        config = update_config(config, updates)
    
    trainer = SRGANDiffusionCascadeTrainer(config)
    trainer.train()


if __name__ == '__main__':
    main()
