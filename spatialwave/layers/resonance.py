import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

class ResonanceLayer(nn.Module):
    """
    Computes energy gain based on wave constructive interference (local phase alignment)
    and applies action-based energy consumption (metabolism).
    """
    def __init__(self, latent_dim: int, beta: float = 0.5, gamma: float = 0.05):
        """
        Args:
            latent_dim: Latent dimension D.
            beta: Scale factor for energy updates from resonance.
            gamma: Action cost scale factor (metabolic cost of state change).
        """
        super().__init__()
        self.latent_dim = latent_dim
        self.beta = beta
        self.gamma = gamma
        
        # State projection to generate proposed amplitude updates
        self.project_state = nn.Linear(latent_dim, latent_dim)
        
        # Learnable gating parameters based on energy
        self.energy_gate_scale = nn.Parameter(torch.ones(1))
        self.energy_gate_bias = nn.Parameter(torch.zeros(1))

        # Uniform 3D convolution kernel for neighbor state pooling (excluding center)
        kernel = torch.ones((1, 1, 3, 3, 3)) / 26.0
        kernel[0, 0, 1, 1, 1] = 0.0
        self.register_buffer("neighbor_kernel", kernel)

    def forward(self, field) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Calculates local constructive interference alignment and updates field parameters.
        
        Returns:
            Tuple of (updated_amplitude, updated_energy, updated_activity_score).
        """
        device = field.amplitude.device
        h = field.get_state() # Instantaneous wave state [B, X, Y, Z, D]
        
        # 1. Proposed update based on current state
        proposed_update = torch.tanh(self.project_state(h))
        
        # 2. Gating update based on energy level
        energy_gate = torch.sigmoid(
            self.energy_gate_scale * field.energy.unsqueeze(-1) + self.energy_gate_bias
        )
        updated_amp = field.amplitude + energy_gate * proposed_update
        
        # 3. Compute activity score (magnitude of update)
        diff = updated_amp - field.amplitude
        activity = torch.norm(diff, p=2, dim=-1) # [B, X, Y, Z]
        
        # 4. Constructive Interference Calculation: alignment with neighboring cells
        # Normalize wave states
        h_norm = F.normalize(h, p=2, dim=-1) # [B, X, Y, Z, D]
        h_norm_perm = h_norm.permute(0, 4, 1, 2, 3) # [B, D, X, Y, Z]
        
        # Average neighbor direction using grouped 3D conv
        # neighbor_kernel is [1, 1, 3, 3, 3], expanded to [D, 1, 3, 3, 3] for grouped conv
        kernel_expanded = self.neighbor_kernel.expand(self.latent_dim, 1, 3, 3, 3)
        avg_neighbor = F.conv3d(
            h_norm_perm,
            kernel_expanded,
            groups=self.latent_dim,
            padding=1
        ).permute(0, 2, 3, 4, 1) # [B, X, Y, Z, D]
        
        # Dot product measures phase/state alignment (interference): -1.0 to 1.0
        interference = torch.sum(h_norm * avg_neighbor, dim=-1) # [B, X, Y, Z]
        resonance_gain = torch.relu(interference) # Keep only constructive alignment
        
        # 5. Metabolism update: E_new = E + beta * gain - gamma * activity
        cost_action = self.gamma * activity
        updated_energy = field.energy + self.beta * resonance_gain - cost_action
        updated_energy = torch.clamp(updated_energy, min=0.0, max=5.0)
        
        # Update activity score
        updated_activity = 0.9 * field.activity_score + 0.1 * activity
        
        return updated_amp, updated_energy, updated_activity
