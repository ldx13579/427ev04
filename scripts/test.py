import os
import sys
import argparse
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import get_config, Config
from data import get_dataset, get_test_transforms, get_dataloader
from models import get_generator, load_checkpoint, get_multiscale_discriminator
from utils import (
    get_logger, 
    MetricTracker, 
    calculate_metrics, 
    save_batch_comparisons, 
    save_image, 
    denormalize,
    get_fid_calculator,
    get_inference_timer
)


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
        self._build_fid_calculator()
        self._build_inference_timer()
        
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
    
    def _build_fid_calculator(self):
        eval_config = getattr(self.config, 'evaluation', None)
        fid_config = getattr(eval_config, 'fid', None) if eval_config else None
        use_fid = getattr(fid_config, 'use_fid', True) if fid_config else True
        
        if use_fid and len(self.test_dataset) > 0:
            self.logger.info("Building FID calculator...")
            self.fid_calculator = get_fid_calculator(self.config, device=str(self.device))
            
            self.logger.info("Precomputing real statistics for FID...")
            self.fid_calculator.compute_real_statistics(self.test_loader)
            self.logger.info("FID real statistics computed.")
        else:
            self.fid_calculator = None
            self.logger.info("FID calculation disabled.")
    
    def _build_inference_timer(self):
        self.logger.info("Building inference timer...")
        self.inference_timer = get_inference_timer(self.config, device=str(self.device))
    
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
        
        if self.fid_calculator is not None:
            self.logger.info("Computing FID...")
            fid_metrics = self.fid_calculator.evaluate(
                self.generator, 
                self.test_loader
            )
            avg_metrics.update(fid_metrics)
            self.logger.info(f"FID: {fid_metrics['fid']:.4f}")
        
        self.logger.info("Test Results:")
        self.logger.info(f"  Average PSNR: {avg_metrics['psnr']:.4f} dB")
        self.logger.info(f"  Average SSIM: {avg_metrics['ssim']:.4f}")
        if 'fid' in avg_metrics:
            self.logger.info(f"  FID: {avg_metrics['fid']:.4f}")
        
        return avg_metrics
    
    def measure_inference_time(
        self,
        input_shape: tuple = (3, 64, 64),
        batch_sizes: Optional[List[int]] = None
    ) -> Dict:
        self.logger.info("Measuring inference time...")
        
        self.generator.eval()
        
        if batch_sizes is None:
            batch_sizes = [1, 2, 4, 8, 16]
        
        results = {}
        
        for batch_size in batch_sizes:
            input_tensor = torch.randn(
                batch_size, *input_shape,
                device=self.device
            )
            
            self.logger.info(f"\nMeasuring with batch size: {batch_size}")
            batch_results = self.inference_timer.measure_single_inference(
                self.generator, input_tensor,
                iterations=min(self.inference_timer.test_iterations // batch_size + 1, 50)
            )
            batch_results['batch_size'] = batch_size
            
            results[batch_size] = batch_results
            
            self.logger.info(f"  Mean time per image: {batch_results['mean_per_image_ms']:.4f} ms")
            self.logger.info(f"  FPS: {batch_results['fps']:.2f}")
        
        return results
    
    def test_single_image(
        self,
        image_path: str,
        save_path: str = None,
        save_comparison: bool = True,
        measure_time: bool = True
    ) -> Dict:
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
        
        if measure_time:
            self.logger.info("Warming up...")
            with torch.no_grad():
                for _ in range(10):
                    _ = self.generator(lr_image)
            
            self.inference_timer._sync()
            
            self.logger.info("Measuring inference time...")
            times = []
            with torch.no_grad():
                for _ in range(100):
                    self.inference_timer._sync()
                    start = torch.cuda.Event(enable_timing=True) if 'cuda' in str(self.device) else None
                    end = torch.cuda.Event(enable_timing=True) if 'cuda' in str(self.device) else None
                    
                    if start is not None:
                        start.record()
                    start_time = time.perf_counter()
                    
                    sr_image = self.generator(lr_image)
                    
                    if end is not None:
                        end.record()
                    self.inference_timer._sync()
                    
                    if start is not None and end is not None:
                        elapsed = start.elapsed_time(end)
                    else:
                        elapsed = (time.perf_counter() - start_time) * 1000
                    
                    times.append(elapsed)
            
            import numpy as np
            times = np.array(times)
            inference_time = {
                'mean_ms': float(np.mean(times)),
                'std_ms': float(np.std(times)),
                'median_ms': float(np.median(times)),
                'min_ms': float(np.min(times)),
                'max_ms': float(np.max(times))
            }
            self.logger.info(f"Single image inference time:")
            self.logger.info(f"  Mean: {inference_time['mean_ms']:.4f} ms")
            self.logger.info(f"  Median: {inference_time['median_ms']:.4f} ms")
            self.logger.info(f"  Std: {inference_time['std_ms']:.4f} ms")
        else:
            with torch.no_grad():
                sr_image = self.generator(lr_image)
            inference_time = None
        
        metrics = calculate_metrics(sr_image, hr_image)
        
        self.logger.info(f"Single Image Test Results:")
        self.logger.info(f"  PSNR: {metrics['psnr']:.4f} dB")
        self.logger.info(f"  SSIM: {metrics['ssim']:.4f}")
        
        if save_path is not None:
            from utils.visualization import save_comparison_images
            if save_comparison:
                save_comparison_images(
                    lr_image, sr_image, hr_image,
                    save_path=save_path
                )
            else:
                save_image(sr_image, save_path)
            
            self.logger.info(f"Result saved to: {save_path}")
        
        result = {
            'psnr': metrics['psnr'],
            'ssim': metrics['ssim']
        }
        
        if inference_time is not None:
            result['inference_time'] = inference_time
        
        return result


import time


def main():
    parser = argparse.ArgumentParser(description='SRGAN Testing')
    parser.add_argument('--config', type=str, default=None, help='Path to config file')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--image_path', type=str, default=None, help='Path to single image for testing')
    parser.add_argument('--save_path', type=str, default=None, help='Path to save result image')
    parser.add_argument('--device', type=str, default=None, help='Device to use (cuda/cpu)')
    parser.add_argument('--no_fid', action='store_true', help='Disable FID calculation')
    parser.add_argument('--measure_time', action='store_true', help='Measure inference time')
    
    args = parser.parse_args()
    
    config = get_config(args.config)
    
    updates = {}
    if args.no_fid:
        if 'evaluation' not in updates:
            updates['evaluation'] = {}
        if 'fid' not in updates['evaluation']:
            updates['evaluation']['fid'] = {}
        updates['evaluation']['fid']['use_fid'] = False
    
    if updates:
        from config import update_config
        config = update_config(config, updates)
    
    tester = SRGANTester(
        config=config,
        checkpoint_path=args.checkpoint,
        device=args.device
    )
    
    if args.image_path:
        result = tester.test_single_image(
            image_path=args.image_path,
            save_path=args.save_path,
            measure_time=args.measure_time
        )
    else:
        metrics = tester.test()
        
        if args.measure_time:
            input_shape = (3, tester.config.data.image_size // tester.config.data.scale_factor,
                          tester.config.data.image_size // tester.config.data.scale_factor)
            inference_results = tester.measure_inference_time(input_shape=input_shape)


if __name__ == '__main__':
    main()
