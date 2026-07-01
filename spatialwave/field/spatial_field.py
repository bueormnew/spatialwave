import torch
import torch.nn as nn
from typing import Tuple

class SpatialField(nn.Module):
    """
    Represents the 3D wave field of the Spatial Wave Transformer.
    Stores and manages physical wave variables:
      - amplitude: [B, X, Y, Z, D]
      - frequency: [B, X, Y, Z, D]
      - phase_angle: [B, X, Y, Z, D] (dynamically integrated phase: theta = theta + omega * dt)
      - phase_offset: [B, X, Y, Z, D] (constant phase offset: phi)
      - energy: [B, X, Y, Z]
      - activity_score: [B, X, Y, Z]
    """
    def __init__(self, size: Tuple[int, int, int], latent_dim: int):
        super().__init__()
        self.size = size  # (X, Y, Z)
        self.latent_dim = latent_dim
        
        # Transient simulation buffers (not saved in model checkpoints)
        self.register_buffer("amplitude", torch.empty(0), persistent=False)
        self.register_buffer("frequency", torch.empty(0), persistent=False)
        self.register_buffer("phase_angle", torch.empty(0), persistent=False)
        self.register_buffer("phase_offset", torch.empty(0), persistent=False)
        self.register_buffer("energy", torch.empty(0), persistent=False)
        self.register_buffer("activity_score", torch.empty(0), persistent=False)

    @property
    def X(self) -> int:
        return self.size[0]

    @property
    def Y(self) -> int:
        return self.size[1]

    @property
    def Z(self) -> int:
        return self.size[2]

    def initialize(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32):
        """Resets the wave simulation state variables for a new forward pass."""
        self.amplitude = torch.zeros(
            (batch_size, self.X, self.Y, self.Z, self.latent_dim),
            device=device,
            dtype=dtype
        )
        # Initialize frequency to 1.0 (baseline frequency)
        self.frequency = torch.ones(
            (batch_size, self.X, self.Y, self.Z, self.latent_dim),
            device=device,
            dtype=dtype
        )
        self.phase_angle = torch.zeros(
            (batch_size, self.X, self.Y, self.Z, self.latent_dim),
            device=device,
            dtype=dtype
        )
        self.phase_offset = torch.zeros(
            (batch_size, self.X, self.Y, self.Z, self.latent_dim),
            device=device,
            dtype=dtype
        )
        self.energy = torch.zeros(
            (batch_size, self.X, self.Y, self.Z),
            device=device,
            dtype=dtype
        )
        self.activity_score = torch.zeros(
            (batch_size, self.X, self.Y, self.Z),
            device=device,
            dtype=dtype
        )

    def get_state(self) -> torch.Tensor:
        """
        Calculates and returns the instantaneous latent state H_t of the field.
        H_t = amplitude * sin(phase_angle + phase_offset)
        """
        return self.amplitude * torch.sin(self.phase_angle + self.phase_offset)

    def inject(self, coords: torch.Tensor, embeddings: torch.Tensor, energy_val: float = 1.0):
        """
        Injects embeddings as amplitudes, resets phase parameters, and boosts energy at coordinates.
        """
        batch_size = embeddings.shape[0]
        L = coords.shape[0]
        
        x_indices = coords[:, 0]
        y_indices = coords[:, 1]
        z_indices = coords[:, 2]

        for b in range(batch_size):
            self.amplitude[b, x_indices, y_indices, z_indices, :] = embeddings[b]
            # Reset phases and frequency to defaults for new signals
            self.frequency[b, x_indices, y_indices, z_indices, :] = 1.0
            self.phase_angle[b, x_indices, y_indices, z_indices, :] = 0.0
            self.phase_offset[b, x_indices, y_indices, z_indices, :] = 0.0
            
            # Boost energy & activity
            self.energy[b, x_indices, y_indices, z_indices] = energy_val
            self.activity_score[b, x_indices, y_indices, z_indices] = energy_val

    def extract(self, coords: torch.Tensor) -> torch.Tensor:
        """
        Extracts the instantaneous latent states at specified coordinates.
        """
        batch_size = self.amplitude.shape[0]
        L = coords.shape[0]
        
        x_indices = coords[:, 0]
        y_indices = coords[:, 1]
        z_indices = coords[:, 2]
        
        state_volume = self.get_state()
        
        extracted = torch.zeros(
            (batch_size, L, self.latent_dim),
            device=state_volume.device,
            dtype=state_volume.dtype
        )
        for b in range(batch_size):
            extracted[b] = state_volume[b, x_indices, y_indices, z_indices, :]
            
        return extracted

    def decay(self, decay_rate: float):
        """Decays the energy and activity scores across the entire field."""
        if self.energy.numel() > 0:
            self.energy = self.energy * decay_rate
            self.activity_score = self.activity_score * decay_rate
