import os
import sys
import argparse
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import get_config, Config
from data import get_dataset, get_test_transforms, get_dataloader
from models import get_generator, load_checkpoint
from utils import get_logger, MetricTracker, calculate_metrics, save_batch_comparisons, save_image, denormalize


class SRGANTester:
    def __init__(
        self,
        config: Config,
        checkpoint_path: str,
        device: str = None
    ):
        self.config = config
        self.checkpoint_path = checkpoint_path
        
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.logger = get_logger(
            'srgan_tester',
            log_dir=config.logging.log_dir
        )
        
        self.logger.info(f"Using device: {self.device}")
        
        self._build_model()
        self._load_checkpoint()
        self._build_data_loader()
        
        self.metric_tracker = MetricTracker()
    
    def _build_model(self):
        self.logger.info("Building model...")
        
        self.generator = get_generator(self.config)
        self.generator.to(self.device)
        
        total_params = sum(p.numel() for p in self.generator.parameters())
        self.logger.info(f"Generator parameters: {total_params:,}")
    
    def _load_checkpoint(self):
        self.logger.info(f"Loading checkpoint from: {self.checkpoint_path}")
        
        epoch, best_psnr = load_checkpoint(
            self.checkpoint_path,
            self.generator,
            device=str(self.device)
        )
        
        self.logger.info(f"Loaded checkpoint from epoch {epoch}, best PSNR: {best_psnr:.4f}")
    
    def _build_data_loader(self):
        self.logger.info("Building data loader...")
        
        test_transform = get_test_transforms(
            image_size=self.config.data.image_size
        )
        
        lr_mode = getattr(self.config.data, 'lr_mode', 'simulated')
        lr_data_dir = getattr(self.config.data, 'lr_data_dir', None)
        
        self.test_dataset = get_dataset(
            data_dir=self.config.data.data_dir,
            image_size=self.config.data.image_size,
            scale_factor=self.config.data.scale_factor,
            transform=test_transform,
            train=False,
            train_split=self.config.data.train_split,
            val_split=self.config.data.val_split,
            lr_mode=lr_mode,
            lr_data_dir=lr_data_dir
        )
        
        self.test_loader = get_dataloader(
            self.test_dataset,
            batch_size=self.config.training.batch_size,
            shuffle=False,
            num_workers=self.config.data.num_workers,
            pin_memory=self.config.data.pin_memory
        )
        
        self.logger.info(f"Test samples: {len(self.test_dataset)}")
        self.logger.info(f"LR mode: {lr_mode}")
    
    def test(self, save_results: bool = True) -> Dict[str, float]:
        self.generator.eval()
        
        self.metric_tracker.reset()
        
        all_metrics = []
        
        pbar = tqdm(self.test_loader, desc="Testing")
        
        with torch.no_grad():
            for batch_idx, (lr_imgs, hr_imgs) in enumerate(pbar):
                lr_imgs = lr_imgs.to(self.device)
                hr_imgs = hr_imgs.to(self.device)
                
                batch_size = lr_imgs.size(0)
                
                sr_imgs = self.generator(lr_imgs)
                
                for i in range(batch_size):
                    metrics = calculate_metrics(
                        sr_imgs[i:i+1], 
                        hr_imgs[i:i+1]
                    )
                    all_metrics.append(metrics)
                    self.metric_tracker.update(metrics, 1)
                
                pbar.set_postfix({
                    'PSNR': f"{self.metric_tracker.metrics['psnr'].avg:.4f}",
                    'SSIM': f"{self.metric_tracker.metrics['ssim'].avg:.4f}"
                })
                
                if save_results and self.config.evaluation.save_results:
                    save_batch_comparisons(
                        lr_imgs, sr_imgs, hr_imgs,
                        save_dir=os.path.join(self.config.evaluation.result_dir, 'test'),
                        prefix=f'batch_{batch_idx}'
                    )
        
        avg_metrics = self.metric_tracker.get_averages()
        
        self.logger.info("Test Results:")
        self.logger.info(f"  Average PSNR: {avg_metrics['psnr']:.4f} dB")
        self.logger.info(f"  Average SSIM: {avg_metrics['ssim']:.4f}")
        
        return avg_metrics
    
    def test_single_image(
        self,
        image_path: str,
        save_path: str = None,
        save_comparison: bool = True
    ) -> Dict[str, float]:
        from PIL import Image
        import torchvision.transforms as transforms
        
        self.generator.eval()
        
        image = Image.open(image_path).convert('RGB')
        
        test_transform = get_test_transforms(
            image_size=self.config.data.image_size
        )
        
        hr_image = test_transform(image).unsqueeze(0).to(self.device)
        
        import torch.nn.functional as F
        lr_size = self.config.data.image_size // self.config.data.scale_factor
        lr_image = F.interpolate(
            hr_image, 
            size=(lr_size, lr_size), 
            mode='bicubic',
            align_corners=False
        )
        
        with torch.no_grad():
            sr_image = self.generator(lr_image)
        
        metrics = calculate_metrics(sr_image, hr_image)
        
        self.logger.info(f"Single Image Test Results:")
        self.logger.info(f"  PSNR: {metrics['psnr']:.4f} dB")
        self.logger.info(f"  SSIM: {metrics['ssim']:.4f}")
        
        if save_path is not None:
            if save_comparison:
                save_comparison_images(
                    lr_image, sr_image, hr_image,
                    save_path=save_path
                )
            else:
                save_image(sr_image, save_path)
            
            self.logger.info(f"Result saved to: {save_path}")
        
        return metrics


def main():
    parser = argparse.ArgumentParser(description='SRGAN Testing')
    parser.add_argument('--config', type=str, default=None, help='Path to config file')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--image_path', type=str, default=None, help='Path to single image for testing')
    parser.add_argument('--save_path', type=str, default=None, help='Path to save result image')
    parser.add_argument('--device', type=str, default=None, help='Device to use (cuda/cpu)')
    
    args = parser.parse_args()
    
    config = get_config(args.config)
    
    tester = SRGANTester(
        config=config,
        checkpoint_path=args.checkpoint,
        device=args.device
    )
    
    if args.image_path:
        tester.test_single_image(
            image_path=args.image_path,
            save_path=args.save_path
        )
    else:
        tester.test()


if __name__ == '__main__':
    main()
