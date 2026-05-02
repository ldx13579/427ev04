import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List
import math


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)


def linear_beta_schedule(timesteps: int, beta_start: float = 0.0001, beta_end: float = 0.02) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, timesteps)


class DiffusionSampler(nn.Module):
    def __init__(
        self,
        timesteps: int = 1000,
        schedule: str = 'cosine',
        device: str = None
    ):
        super().__init__()
        
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        
        self.timesteps = timesteps
        
        if schedule == 'cosine':
            betas = cosine_beta_schedule(timesteps)
        elif schedule == 'linear':
            betas = linear_beta_schedule(timesteps)
        else:
            raise ValueError(f"Unknown schedule: {schedule}")
        
        self.register_buffer('betas', betas.to(self.device))
        
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        
        sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
        
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        
        self.register_buffer('alphas', alphas.to(self.device))
        self.register_buffer('alphas_cumprod', alphas_cumprod.to(self.device))
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev.to(self.device))
        self.register_buffer('sqrt_alphas_cumprod', sqrt_alphas_cumprod.to(self.device))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', sqrt_one_minus_alphas_cumprod.to(self.device))
        self.register_buffer('posterior_variance', posterior_variance.to(self.device))
        
        posterior_log_variance_clipped = torch.log(torch.max(posterior_variance, torch.tensor(1e-20)))
        self.register_buffer('posterior_log_variance_clipped', posterior_log_variance_clipped.to(self.device))
        
        sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
        self.register_buffer('sqrt_recip_alphas', sqrt_recip_alphas.to(self.device))
        
        posterior_mean_coef1 = betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        posterior_mean_coef2 = (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)
        self.register_buffer('posterior_mean_coef1', posterior_mean_coef1.to(self.device))
        self.register_buffer('posterior_mean_coef2', posterior_mean_coef2.to(self.device))
    
    def q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if noise is None:
            noise = torch.randn_like(x_start)
        
        sqrt_alphas_cumprod_t = self._extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        
        x_t = sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
        
        return x_t, noise
    
    def _extract(self, a: torch.Tensor, t: torch.Tensor, x_shape: Tuple[int, ...]) -> torch.Tensor:
        batch_size = t.shape[0]
        out = a.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))
    
    def predict_start_from_noise(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor
    ) -> torch.Tensor:
        sqrt_recip_alphas_cumprod_t = self._extract(torch.sqrt(1.0 / self.alphas_cumprod), t, x_t.shape)
        sqrt_recipm1_alphas_cumprod_t = self._extract(torch.sqrt(1.0 / self.alphas_cumprod - 1), t, x_t.shape)
        
        return sqrt_recip_alphas_cumprod_t * x_t - sqrt_recipm1_alphas_cumprod_t * noise
    
    def q_posterior(
        self,
        x_start: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        posterior_mean = (
            self._extract(self.posterior_mean_coef1, t, x_t.shape) * x_start +
            self._extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = self._extract(self.posterior_variance, t, x_t.shape)
        return posterior_mean, posterior_variance
    
    def p_mean_variance(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        clip_denoised: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if cond is not None:
            model_input = torch.cat([x_t, cond], dim=1)
        else:
            model_input = x_t
        
        model_output = model(model_input, t)
        
        x_recon = self.predict_start_from_noise(x_t, t, model_output)
        
        if clip_denoised:
            x_recon = torch.clamp(x_recon, -1.0, 1.0)
        
        model_mean, posterior_variance = self.q_posterior(x_recon, x_t, t)
        posterior_log_variance = self._extract(self.posterior_log_variance_clipped, t, x_t.shape)
        
        return model_mean, posterior_log_variance
    
    @torch.no_grad()
    def p_sample(
        self,
        model: nn.Module,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        clip_denoised: bool = True
    ) -> torch.Tensor:
        model_mean, model_log_variance = self.p_mean_variance(model, x, t, cond, clip_denoised)
        
        noise = torch.randn_like(x)
        
        nonzero_mask = (1 - (t == 0).float()).reshape(x.shape[0], *((1,) * (len(x.shape) - 1)))
        
        return model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise
    
    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        shape: Tuple[int, ...],
        cond: Optional[torch.Tensor] = None,
        return_all_timesteps: bool = False
    ) -> torch.Tensor:
        b = shape[0]
        img = torch.randn(shape, device=self.device)
        
        imgs = []
        
        for i in reversed(range(0, self.timesteps)):
            t = torch.full((b,), i, device=self.device, dtype=torch.long)
            img = self.p_sample(model, img, t, cond=cond)
            if return_all_timesteps:
                imgs.append(img)
        
        if return_all_timesteps:
            return torch.stack(imgs, dim=1)
        
        return img
    
    @torch.no_grad()
    def sample_from_cond(
        self,
        model: nn.Module,
        cond: torch.Tensor,
        target_size: Optional[Tuple[int, int]] = None,
        return_all_timesteps: bool = False
    ) -> torch.Tensor:
        batch_size = cond.shape[0]
        
        if target_size is None:
            target_size = (cond.shape[2] * 4, cond.shape[3] * 4)
        
        initial_noise = torch.randn(
            batch_size, 3, target_size[0], target_size[1],
            device=self.device
        )
        
        cond_upsampled = F.interpolate(
            cond, 
            size=target_size,
            mode='bicubic',
            align_corners=False
        )
        
        return self.sample(
            model,
            initial_noise.shape,
            cond=cond_upsampled,
            return_all_timesteps=return_all_timesteps
        )
    
    def get_loss(
        self,
        model: nn.Module,
        x_start: torch.Tensor,
        t: Optional[torch.Tensor] = None,
        cond: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = x_start.shape[0]
        
        if t is None:
            t = torch.randint(0, self.timesteps, (batch_size,), device=self.device).long()
        
        if noise is None:
            noise = torch.randn_like(x_start)
        
        x_noisy, noise = self.q_sample(x_start, t, noise=noise)
        
        if cond is not None:
            if cond.shape[2] != x_noisy.shape[2] or cond.shape[3] != x_noisy.shape[3]:
                cond = F.interpolate(
                    cond,
                    size=(x_noisy.shape[2], x_noisy.shape[3]),
                    mode='bicubic',
                    align_corners=False
                )
            model_input = torch.cat([x_noisy, cond], dim=1)
        else:
            model_input = x_noisy
        
        predicted_noise = model(model_input, t)
        
        loss = F.mse_loss(predicted_noise, noise)
        
        return loss, predicted_noise


def get_diffusion_sampler(
    config=None,
    device: str = None,
    **kwargs
) -> DiffusionSampler:
    if config is not None:
        diffusion_config = getattr(config, 'diffusion', None)
        
        if diffusion_config is not None:
            params = {
                'timesteps': getattr(diffusion_config, 'timesteps', 1000),
                'schedule': getattr(diffusion_config, 'schedule', 'cosine'),
            }
            params.update(kwargs)
        else:
            params = kwargs
    else:
        params = kwargs
    
    return DiffusionSampler(**params, device=device)
