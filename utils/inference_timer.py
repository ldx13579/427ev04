import torch
import time
import numpy as np
from typing import Optional, Dict, List, Tuple
from tqdm import tqdm

from config import Config


class InferenceTimer:
    def __init__(
        self,
        warmup_iterations: int = 10,
        test_iterations: int = 100,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        self.warmup_iterations = warmup_iterations
        self.test_iterations = test_iterations
        self.device = torch.device(device)
        self.use_cuda = 'cuda' in str(self.device)
    
    def _sync(self):
        if self.use_cuda:
            torch.cuda.synchronize()
    
    def measure_single_inference(
        self,
        model,
        input_tensor: torch.Tensor,
        iterations: Optional[int] = None
    ) -> Dict[str, float]:
        if iterations is None:
            iterations = self.test_iterations
        
        model.eval()
        
        with torch.no_grad():
            for _ in range(self.warmup_iterations):
                _ = model(input_tensor)
            self._sync()
        
        times = []
        
        with torch.no_grad():
            for _ in tqdm(range(iterations), desc="Measuring inference time"):
                self._sync()
                start_time = time.perf_counter()
                
                _ = model(input_tensor)
                
                self._sync()
                end_time = time.perf_counter()
                
                times.append(end_time - start_time)
        
        times = np.array(times)
        
        results = {
            'mean_ms': float(np.mean(times) * 1000),
            'std_ms': float(np.std(times) * 1000),
            'median_ms': float(np.median(times) * 1000),
            'min_ms': float(np.min(times) * 1000),
            'max_ms': float(np.max(times) * 1000),
            'fps': float(1.0 / np.mean(times)),
            'total_samples': iterations
        }
        
        return results
    
    def measure_batch_inference(
        self,
        model,
        dataloader,
        max_batches: Optional[int] = None
    ) -> Dict[str, float]:
        model.eval()
        
        all_times = []
        total_samples = 0
        
        for batch_idx, (lr_images, _) in enumerate(tqdm(dataloader, desc="Measuring batch inference time")):
            if max_batches is not None and batch_idx >= max_batches:
                break
            
            lr_images = lr_images.to(self.device)
            batch_size = lr_images.size(0)
            
            for _ in range(self.warmup_iterations // 10 if self.warmup_iterations > 10 else 1):
                _ = model(lr_images)
            self._sync()
            
            self._sync()
            start_time = time.perf_counter()
            
            _ = model(lr_images)
            
            self._sync()
            end_time = time.perf_counter()
            
            batch_time = end_time - start_time
            all_times.append(batch_time)
            total_samples += batch_size
        
        all_times = np.array(all_times)
        
        results = {
            'mean_batch_ms': float(np.mean(all_times) * 1000),
            'std_batch_ms': float(np.std(all_times) * 1000),
            'mean_per_image_ms': float((np.mean(all_times) / dataloader.batch_size) * 1000) if dataloader.batch_size else 0,
            'total_batches': len(all_times),
            'total_samples': total_samples,
            'fps': float(total_samples / np.sum(all_times)) if np.sum(all_times) > 0 else 0
        }
        
        return results
    
    def measure_with_different_batch_sizes(
        self,
        model,
        input_shape: Tuple[int, int, int] = (3, 64, 64),
        batch_sizes: List[int] = [1, 2, 4, 8, 16]
    ) -> Dict[int, Dict[str, float]]:
        results = {}
        
        for batch_size in batch_sizes:
            input_tensor = torch.randn(
                batch_size, *input_shape,
                device=self.device
            )
            
            print(f"\nMeasuring with batch size: {batch_size}")
            batch_results = self.measure_single_inference(
                model, input_tensor,
                iterations=min(self.test_iterations // batch_size + 1, 50)
            )
            batch_results['batch_size'] = batch_size
            
            results[batch_size] = batch_results
        
        return results


def get_inference_timer(
    config: Optional[Config] = None,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    **kwargs
) -> InferenceTimer:
    if config is not None:
        inference_config = getattr(config.evaluation, 'inference', None)
        
        if inference_config is None:
            params = {}
        else:
            params = {
                'warmup_iterations': getattr(inference_config, 'warmup_iterations', 10),
                'test_iterations': getattr(inference_config, 'test_iterations', 100)
            }
        
        params.update(kwargs)
        params['device'] = device
    else:
        params = kwargs
        params.setdefault('device', device)
        params.setdefault('warmup_iterations', 10)
        params.setdefault('test_iterations', 100)
    
    return InferenceTimer(**params)
