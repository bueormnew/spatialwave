import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

class LocalPropagationLayer(nn.Module):
    """
    Propagates wave parameters (amplitude, frequency, phase) and energy locally.
    Enforces causal 3D Conv masks, dynamic frequency integration, amplitude damping,
    metabolic baseline cost, and energy-based execution gating.
    """
    def __init__(
        self,
        latent_dim: int,
        grid_size: Tuple[int, int, int],
        alpha: float = 0.5,
        damping: float = 0.8,
        e_min: float = 0.1,
        metabolic_rate: float = 0.02
    ):
        """
        Args:
            latent_dim: Latent dimension D.
            grid_size: (X, Y, Z) field dimensions.
            alpha: Energy diffusion rate.
            damping: Amplitude friction/damping factor alpha_a.
            e_min: Energy threshold below which cell updates are bypassed.
            metabolic_rate: Baseline energy consumption cost per cycle.
        """
        super().__init__()
        self.latent_dim = latent_dim
        self.grid_size = grid_size
        self.alpha = alpha
        self.damping = damping
        self.e_min = e_min
        self.metabolic_rate = metabolic_rate

        # Causal Conv3D layers for wave parameter updates
        self.conv_amp = nn.Conv3d(latent_dim, latent_dim, kernel_size=3, padding=1)
        self.conv_phase = nn.Conv3d(latent_dim, latent_dim, kernel_size=3, padding=1)
        
        # Dynamic frequency parameters
        self.freq_project = nn.Linear(latent_dim, latent_dim)
        self.freq_energy_scale = nn.Parameter(torch.ones(1))

        self.register_buffer("causal_mask", self._create_causal_mask())

    def _create_causal_mask(self) -> torch.Tensor:
        X, Y, Z = self.grid_size
        mask = torch.ones((3, 3, 3), dtype=torch.float32)
        for dz in range(3):
            for dy in range(3):
                for dx in range(3):
                    rz = dz - 1
                    ry = dy - 1
                    rx = dx - 1
                    offset = rx + ry * X + rz * X * Y
                    if offset > 0:
                        mask[dz, dy, dx] = 0.0
        return mask.unsqueeze(0).unsqueeze(0)

    def forward(self, field) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Updates the wave parameters and returns:
          (updated_amplitude, updated_frequency, updated_phase_angle, updated_phase_offset)
        Also updates energy by applying baseline metabolism and causal diffusion.
        """
        device = field.amplitude.device
        
        # 1. Compute dormancy mask based on energy threshold
        active_mask = (field.energy >= self.e_min).unsqueeze(-1) # [B, X, Y, Z, 1]
        
        # 2. Get current wave parameters
        amp = field.amplitude.permute(0, 4, 1, 2, 3) # [B, D, X, Y, Z]
        phase_offset = field.phase_offset.permute(0, 4, 1, 2, 3)
        
        # Apply causal masks to convolutive weights
        masked_w_amp = self.conv_amp.weight * self.causal_mask
        masked_w_phase = self.conv_phase.weight * self.causal_mask
        
        # Run convolutions
        amp_update = F.conv3d(amp, masked_w_amp, bias=self.conv_amp.bias, padding=1).permute(0, 2, 3, 4, 1)
        phase_update = F.conv3d(phase_offset, masked_w_phase, bias=self.conv_phase.bias, padding=1).permute(0, 2, 3, 4, 1)
        
        # Proposed updates
        proposed_amp = field.amplitude + F.gelu(amp_update)
        proposed_phase_offset = field.phase_offset + torch.tanh(phase_update)
        
        # Apply amplitude damping/momentum: A_t = damping * A_t-1 + (1-damping) * A_t_proposed
        damped_amp = self.damping * field.amplitude + (1.0 - self.damping) * proposed_amp
        
        # 3. Dynamic frequency update: omega_t = omega_0 * sigmoid(W*H_t + U*E_t)
        h = field.get_state()
        freq_gate = torch.sigmoid(
            self.freq_project(h) + self.freq_energy_scale * field.energy.unsqueeze(-1)
        )
        proposed_frequency = field.frequency * freq_gate
        
        # 4. Integrate Phase Angle: theta_t = theta_t-1 + omega_t
        proposed_phase_angle = field.phase_angle + proposed_frequency
        
        # 5. Apply dormancy gating (dormant cells skip updates)
        new_amp = torch.where(active_mask, damped_amp, field.amplitude)
        new_freq = torch.where(active_mask, proposed_frequency, field.frequency)
        new_phase_angle = torch.where(active_mask, proposed_phase_angle, field.phase_angle)
        new_phase_offset = torch.where(active_mask, proposed_phase_offset, field.phase_offset)
        
        # 6. Energy updates: metabolism and diffusion
        # Consume energy
        metabolic_decay = field.energy - self.metabolic_rate
        metabolic_decay = torch.clamp(metabolic_decay, min=0.0)
        
        # Energy diffusion
        energy_tensor = metabolic_decay.unsqueeze(1)
        diff_kernel = self.causal_mask / self.causal_mask.sum()
        energy_diffused = F.conv3d(energy_tensor, diff_kernel, padding=1).squeeze(1)
        
        new_energy = (1.0 - self.alpha) * metabolic_decay + self.alpha * energy_diffused
        
        return new_amp, new_freq, new_phase_angle, new_phase_offset, new_energy
