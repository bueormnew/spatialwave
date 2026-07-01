import torch
import torch.nn as nn
from typing import Tuple, Optional
from spatialwave.layers.propagation import LocalPropagationLayer
from spatialwave.layers.resonance import ResonanceLayer
from spatialwave.layers.wormhole import WormholeLayer

class IterativeReasoningEngine(nn.Module):
    """
    Manages the multi-cycle propagation, resonance gating, and wormhole shortcuts.
    Updates the wave simulation parameters (amplitude, frequency, phase) and energy.
    """
    def __init__(
        self,
        latent_dim: int,
        grid_size: Tuple[int, int, int],
        cycles: int = 6,
        wormhole_interval: int = 2,
        alpha: float = 0.5,
        damping: float = 0.8,
        e_min: float = 0.1,
        metabolic_rate: float = 0.02,
        beta: float = 0.5,
        gamma: float = 0.05,
        lam: float = 4.0,
        decay_rate: float = 0.9,
        epsilon: Optional[float] = None
    ):
        super().__init__()
        self.cycles = cycles
        self.wormhole_interval = wormhole_interval
        self.decay_rate = decay_rate
        self.epsilon = epsilon
        
        self.propagation = LocalPropagationLayer(
            latent_dim=latent_dim,
            grid_size=grid_size,
            alpha=alpha,
            damping=damping,
            e_min=e_min,
            metabolic_rate=metabolic_rate
        )
        self.resonance = ResonanceLayer(
            latent_dim=latent_dim,
            beta=beta,
            gamma=gamma
        )
        self.wormhole = WormholeLayer(
            latent_dim=latent_dim,
            lam=lam
        )

    def forward(self, field) -> dict:
        """
        Runs the iterative wave propagation cycle over the provided SpatialField.
        
        Returns:
            dict containing:
              - 'cycles_run': number of cycles executed
              - 'early_stopped': bool indicating if loop was stopped early
              - 'energy_history': list of total energy sums at each cycle (for conservation checks)
        """
        early_stopped = False
        cycles_run = 0
        energy_history = []
        
        for c in range(self.cycles):
            cycles_run += 1
            prev_state = field.get_state().clone()
            
            # Record starting energy sum for conservation tracking
            energy_history.append(field.energy.sum())
            
            # 1. Local Propagation (Wave parameter updates)
            new_amp, new_freq, new_phase_angle, new_phase_offset, new_energy = self.propagation(field)
            field.amplitude = new_amp
            field.frequency = new_freq
            field.phase_angle = new_phase_angle
            field.phase_offset = new_phase_offset
            field.energy = new_energy
            
            # 2. Resonance Gating (Wave alignment & action cost metabolism)
            new_amp, new_energy, new_activity = self.resonance(field)
            field.amplitude = new_amp
            field.energy = new_energy
            field.activity_score = new_activity
            
            # 3. Dynamic Wormhole Shortcuts (Energy compatibility routing)
            if self.wormhole_interval > 0 and (c + 1) % self.wormhole_interval == 0:
                field.amplitude = self.wormhole(field)
                
            # 4. Decay energy and activity scores to simulate background dissipation
            field.decay(self.decay_rate)
            
            # 5. Adaptive Stopping Check
            if self.epsilon is not None:
                diff = torch.mean(torch.abs(field.get_state() - prev_state))
                if diff.item() < self.epsilon:
                    early_stopped = True
                    break
                    
        return {
            "cycles_run": cycles_run,
            "early_stopped": early_stopped,
            "energy_history": energy_history
        }
