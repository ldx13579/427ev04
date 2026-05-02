import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Dict
from dataclasses import dataclass

from config import Config
from .generator import Generator, get_generator
from .multiscale_discriminator import MultiscaleDiscriminator, get_multiscale_discriminator
from .diffusion_unet import DiffusionUNet, get_diffusion_unet
from .diffusion_sampler import DiffusionSampler, get_diffusion_sampler
from .reversible_degradation import ReversibleDegradationNet, get_reversible_degradation_net


@dataclass
class CascadeOutput:
    sr_image: torch.Tensor
    diffusion_steps: Optional[torch.Tensor] = None
    intermediate_features: Optional[Dict[str, torch.Tensor]] = None
    discriminator_preds: Optional[List[torch.Tensor]] = None


class SRGANDiffusionCascade(nn.Module):
    def __init__(
        self,
        generator: Optional[Generator] = None,
        diffusion_unet: Optional[DiffusionUNet] = None,
        diffusion_sampler: Optional[DiffusionSampler] = None,
        discriminator: Optional[MultiscaleDiscriminator] = None,
        degradation_net: Optional[ReversibleDegradationNet] = None,
        use_diffusion: bool = True,
        use_degradation_net: bool = False,
        diffusion_steps: int = 50,
        device: str = None
    ):
        super().__init__()
        
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        
        self.generator = generator
        self.diffusion_unet = diffusion_unet
        self.diffusion_sampler = diffusion_sampler
        self.discriminator = discriminator
        self.degradation_net = degradation_net
        
        self.use_diffusion = use_diffusion
        self.use_degradation_net = use_degradation_net
        self.diffusion_steps = diffusion_steps
    
    def _align_upsample_size(
        self,
        lr_size: Tuple[int, int],
        scale_factor: float
    ) -> Tuple[int, int]:
        h = round(lr_size[0] * scale_factor)
        w = round(lr_size[1] * scale_factor)
        return (h, w)
    
    def _initialize_from_generator(
        self,
        sr_base: torch.Tensor,
        start_timestep: int
    ) -> torch.Tensor:
        if self.diffusion_sampler is None:
            return sr_base
        
        b = sr_base.shape[0]
        t = torch.full((b,), start_timestep, device=self.device, dtype=torch.long)
        
        noise = torch.randn_like(sr_base)
        
        x_noisy = self.diffusion_sampler.q_sample(sr_base, t, noise)
        
        return x_noisy
    
    def forward(
        self,
        lr_image: torch.Tensor,
        scale_factor: float = 4.0,
        return_intermediate: bool = False,
        use_discriminator: bool = False,
        diffusion_start_step: Optional[int] = None
    ) -> CascadeOutput:
        b, c, h_lr, w_lr = lr_image.shape
        h_hr, w_hr = self._align_upsample_size((h_lr, w_lr), scale_factor)
        
        intermediate_features = {} if return_intermediate else None
        
        if self.generator is not None:
            sr_base = self.generator(lr_image)
            if sr_base.shape[2] != h_hr or sr_base.shape[3] != w_hr:
                sr_base = F.interpolate(
                    sr_base,
                    size=(h_hr, w_hr),
                    mode='bicubic',
                    align_corners=False
                )
            if return_intermediate:
                intermediate_features['sr_base'] = sr_base
        else:
            sr_base = F.interpolate(
                lr_image,
                size=(h_hr, w_hr),
                mode='bicubic',
                align_corners=False
            )
        
        if self.use_diffusion and self.diffusion_unet is not None and self.diffusion_sampler is not None:
            diffusion_steps = min(self.diffusion_steps, self.diffusion_sampler.timesteps)
            
            if diffusion_start_step is None:
                diffusion_start_step = min(
                    self.diffusion_sampler.timesteps // 4,
                    diffusion_steps * 2
                )
            
            if diffusion_steps < self.diffusion_sampler.timesteps:
                total_skip = diffusion_start_step // diffusion_steps
                timesteps = list(range(0, diffusion_start_step, total_skip))
                timesteps = timesteps[::-1]
            else:
                timesteps = list(range(diffusion_start_step))[::-1]
            
            lr_upsampled = F.interpolate(
                lr_image,
                size=(h_hr, w_hr),
                mode='bicubic',
                align_corners=False
            )
            
            if diffusion_start_step > 0:
                x = self._initialize_from_generator(sr_base, diffusion_start_step)
            else:
                x = sr_base
            
            diffusion_outputs = []
            if return_intermediate:
                diffusion_outputs.append(x.clone())
            
            for t_idx, t in enumerate(timesteps):
                t_tensor = torch.full((b,), t, device=self.device, dtype=torch.long)
                
                model_input = torch.cat([x, lr_upsampled], dim=1)
                model_output = self.diffusion_unet(model_input, t_tensor)
                
                x = self._denoise_step(x, t_tensor, model_output)
                
                if return_intermediate and (t_idx == 0 or t_idx == len(timesteps) - 1):
                    diffusion_outputs.append(x.clone())
            
            sr_image = x
            
            if return_intermediate and diffusion_outputs:
                intermediate_features['diffusion_initial'] = diffusion_outputs[0]
                intermediate_features['diffusion_final'] = diffusion_outputs[-1]
        else:
            sr_image = sr_base
        
        discriminator_preds = None
        if use_discriminator and self.discriminator is not None:
            discriminator_preds, _ = self.discriminator(sr_image)
        
        diffusion_steps_tensor = None
        if self.use_diffusion and return_intermediate:
            diffusion_steps_tensor = torch.tensor([self.diffusion_steps], device=self.device)
        
        return CascadeOutput(
            sr_image=sr_image,
            diffusion_steps=diffusion_steps_tensor,
            intermediate_features=intermediate_features,
            discriminator_preds=discriminator_preds
        )
    
    def _denoise_step(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        predicted_noise: torch.Tensor
    ) -> torch.Tensor:
        if self.diffusion_sampler is None:
            return x
        
        sqrt_recip_alphas_t = self.diffusion_sampler._extract(
            self.diffusion_sampler.sqrt_recip_alphas, t, x.shape
        )
        sqrt_one_minus_alphas_cumprod_t = self.diffusion_sampler._extract(
            self.diffusion_sampler.sqrt_one_minus_alphas_cumprod, t, x.shape
        )
        alphas_cumprod_t = self.diffusion_sampler._extract(
            self.diffusion_sampler.alphas_cumprod, t, x.shape
        )
        alphas_cumprod_prev_t = self.diffusion_sampler._extract(
            self.diffusion_sampler.alphas_cumprod_prev, t, x.shape
        )
        betas_t = self.diffusion_sampler._extract(
            self.diffusion_sampler.betas, t, x.shape
        )
        
        x_recon = (x - sqrt_one_minus_alphas_cumprod_t * predicted_noise) * sqrt_recip_alphas_t
        
        posterior_mean_coef1 = self.diffusion_sampler._extract(
            self.diffusion_sampler.posterior_mean_coef1, t, x.shape
        )
        posterior_mean_coef2 = self.diffusion_sampler._extract(
            self.diffusion_sampler.posterior_mean_coef2, t, x.shape
        )
        
        posterior_mean = posterior_mean_coef1 * x_recon + posterior_mean_coef2 * x
        
        posterior_variance = self.diffusion_sampler._extract(
            self.diffusion_sampler.posterior_variance, t, x.shape
        )
        
        noise = torch.randn_like(x)
        nonzero_mask = (1 - (t == 0).float()).reshape(x.shape[0], 1, 1, 1)
        
        x = posterior_mean + nonzero_mask * torch.sqrt(posterior_variance) * noise
        
        return x
    
    def sample_with_continuous_scale(
        self,
        lr_image: torch.Tensor,
        scale_factor: float,
        return_intermediate: bool = False
    ) -> CascadeOutput:
        return self.forward(
            lr_image,
            scale_factor=scale_factor,
            return_intermediate=return_intermediate
        )
    
    def get_trainable_params(self) -> Dict[str, List[nn.Parameter]]:
        params = {}
        
        if self.generator is not None:
            params['generator'] = list(self.generator.parameters())
        
        if self.diffusion_unet is not None:
            params['diffusion_unet'] = list(self.diffusion_unet.parameters())
        
        if self.discriminator is not None:
            params['discriminator'] = list(self.discriminator.parameters())
        
        if self.degradation_net is not None:
            params['degradation_net'] = list(self.degradation_net.parameters())
        
        return params


class CascadeLoss(nn.Module):
    def __init__(
        self,
        pixel_loss: Optional[nn.Module] = None,
        perceptual_loss: Optional[nn.Module] = None,
        adversarial_loss: Optional[nn.Module] = None,
        diffusion_loss_weight: float = 1.0,
        pixel_weight: float = 1.0,
        perceptual_weight: float = 1.0,
        adversarial_weight: float = 1e-3
    ):
        super().__init__()
        
        self.pixel_loss = pixel_loss
        self.perceptual_loss = perceptual_loss
        self.adversarial_loss = adversarial_loss
        
        self.diffusion_loss_weight = diffusion_loss_weight
        self.pixel_weight = pixel_weight
        self.perceptual_weight = perceptual_weight
        self.adversarial_weight = adversarial_weight
    
    def compute_diffusion_loss(
        self,
        diffusion_unet: nn.Module,
        diffusion_sampler,
        hr_image: torch.Tensor,
        lr_image: torch.Tensor,
        t: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if diffusion_sampler is None:
            return torch.tensor(0.0, device=hr_image.device), None
        
        b = hr_image.shape[0]
        
        if t is None:
            t = torch.randint(0, diffusion_sampler.timesteps, (b,), device=hr_image.device).long()
        
        noise = torch.randn_like(hr_image)
        
        x_noisy, _ = diffusion_sampler.q_sample(hr_image, t, noise=noise)
        
        if lr_image is not None:
            lr_upsampled = F.interpolate(
                lr_image,
                size=(hr_image.shape[2], hr_image.shape[3]),
                mode='bicubic',
                align_corners=False
            )
            model_input = torch.cat([x_noisy, lr_upsampled], dim=1)
        else:
            model_input = x_noisy
        
        predicted_noise = diffusion_unet(model_input, t)
        
        loss = F.mse_loss(predicted_noise, noise)
        
        return loss, predicted_noise
    
    def compute_sr_loss(
        self,
        sr_image: torch.Tensor,
        hr_image: torch.Tensor,
        fake_preds=None,
        real_preds=None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        total_loss = 0.0
        loss_dict = {}
        
        if self.pixel_loss is not None:
            loss_pixel = self.pixel_loss(sr_image, hr_image)
            total_loss = total_loss + self.pixel_weight * loss_pixel
            loss_dict['pixel'] = loss_pixel.item()
        
        if self.perceptual_loss is not None:
            loss_perceptual = self.perceptual_loss(sr_image, hr_image)
            total_loss = total_loss + self.perceptual_weight * loss_perceptual
            loss_dict['perceptual'] = loss_perceptual.item()
        
        if self.adversarial_loss is not None and fake_preds is not None:
            if isinstance(fake_preds, list):
                loss_adv = 0.0
                for idx, pred in enumerate(fake_preds):
                    scale_loss = self.adversarial_loss.forward_generator(pred)
                    loss_adv = loss_adv + scale_loss
                loss_adv = loss_adv / len(fake_preds)
            else:
                loss_adv = self.adversarial_loss.forward_generator(fake_preds)
            
            total_loss = total_loss + self.adversarial_weight * loss_adv
            loss_dict['adversarial'] = loss_adv.item()
        
        loss_dict['total'] = total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss
        
        return total_loss, loss_dict
    
    def compute_discriminator_loss(
        self,
        real_preds,
        fake_preds
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
        if self.adversarial_loss is None:
            return torch.tensor(0.0), torch.tensor(0.0), torch.tensor(0.0), {}
        
        if isinstance(real_preds, list) and isinstance(fake_preds, list):
            total_loss = 0.0
            total_loss_real = 0.0
            total_loss_fake = 0.0
            loss_dict = {}
            
            for idx, (real_pred, fake_pred) in enumerate(zip(real_preds, fake_preds)):
                loss, loss_real, loss_fake = self.adversarial_loss.forward_discriminator(
                    real_pred, fake_pred
                )
                total_loss = total_loss + loss
                total_loss_real = total_loss_real + loss_real
                total_loss_fake = total_loss_fake + loss_fake
                loss_dict[f'scale_{idx}'] = loss.item()
                loss_dict[f'scale_{idx}_real'] = loss_real.item()
                loss_dict[f'scale_{idx}_fake'] = loss_fake.item()
            
            total_loss = total_loss / len(real_preds)
            total_loss_real = total_loss_real / len(real_preds)
            total_loss_fake = total_loss_fake / len(real_preds)
            loss_dict['avg'] = total_loss.item()
            loss_dict['avg_real'] = total_loss_real.item()
            loss_dict['avg_fake'] = total_loss_fake.item()
        else:
            total_loss, total_loss_real, total_loss_fake = self.adversarial_loss.forward_discriminator(
                real_preds, fake_preds
            )
            loss_dict = {
                'total': total_loss.item(),
                'real': total_loss_real.item(),
                'fake': total_loss_fake.item()
            }
        
        return total_loss, total_loss_real, total_loss_fake, loss_dict


def get_srgan_diffusion_cascade(
    config: Optional[Config] = None,
    device: str = None,
    **kwargs
) -> SRGANDiffusionCascade:
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    generator = None
    diffusion_unet = None
    diffusion_sampler = None
    discriminator = None
    degradation_net = None
    use_diffusion = True
    use_degradation_net = False
    diffusion_steps = 50
    
    if config is not None:
        cascade_config = getattr(config, 'cascade', None)
        if cascade_config is not None:
            use_diffusion = getattr(cascade_config, 'use_diffusion', True)
            use_degradation_net = getattr(cascade_config, 'use_degradation_net', False)
            diffusion_steps = getattr(cascade_config, 'diffusion_steps', 50)
        
        model_config = getattr(config, 'model', None)
        if model_config is not None:
            use_generator = getattr(model_config, 'use_generator', True)
            if use_generator:
                generator = get_generator(config)
            
            use_multiscale = True
            disc_config = getattr(model_config, 'discriminator', None)
            if disc_config is not None:
                use_multiscale = getattr(disc_config, 'use_multiscale', True)
            
            if use_multiscale:
                discriminator = get_multiscale_discriminator(config)
            else:
                from .discriminator import get_discriminator
                discriminator = get_discriminator(config)
        
        diffusion_config = getattr(config, 'diffusion', None)
        if diffusion_config is not None and use_diffusion:
            diffusion_unet = get_diffusion_unet(config, in_channels=6, out_channels=3)
            diffusion_sampler = get_diffusion_sampler(config, device=device)
        
        degradation_config = getattr(config, 'degradation', None)
        if degradation_config is not None and use_degradation_net:
            degradation_net = get_reversible_degradation_net(config)
    
    params = {
        'generator': generator,
        'diffusion_unet': diffusion_unet,
        'diffusion_sampler': diffusion_sampler,
        'discriminator': discriminator,
        'degradation_net': degradation_net,
        'use_diffusion': use_diffusion,
        'use_degradation_net': use_degradation_net,
        'diffusion_steps': diffusion_steps,
        'device': device
    }
    params.update(kwargs)
    
    return SRGANDiffusionCascade(**params)


def get_cascade_loss(
    config: Optional[Config] = None,
    device: str = None,
    **kwargs
) -> CascadeLoss:
    pixel_loss = None
    perceptual_loss = None
    adversarial_loss = None
    
    if config is not None:
        from losses import get_pixel_loss, get_perceptual_loss, get_adversarial_loss
        
        pixel_loss = get_pixel_loss(config)
        perceptual_loss = get_perceptual_loss(config, device=device)
        adversarial_loss = get_adversarial_loss(config)
        
        loss_config = getattr(config, 'loss', None)
        if loss_config is not None:
            params = {
                'pixel_loss': pixel_loss,
                'perceptual_loss': perceptual_loss,
                'adversarial_loss': adversarial_loss,
                'diffusion_loss_weight': getattr(loss_config, 'diffusion_loss_weight', 1.0),
                'pixel_weight': getattr(loss_config, 'pixel_weight', 1.0),
                'perceptual_weight': getattr(loss_config, 'perceptual_weight', 1.0),
                'adversarial_weight': getattr(loss_config, 'adversarial_weight', 1e-3)
            }
            params.update(kwargs)
        else:
            params = {
                'pixel_loss': pixel_loss,
                'perceptual_loss': perceptual_loss,
                'adversarial_loss': adversarial_loss,
                **kwargs
            }
    else:
        params = kwargs
    
    return CascadeLoss(**params)
