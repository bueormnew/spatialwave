import json
from typing import Tuple, Union, Optional, Dict, Any

class SpatialWaveConfig:
    """
    Configuration class storing model hyperparameters.
    Supports serialization to and deserialization from JSON files.
    """
    def __init__(
        self,
        vocab_size: int = 1000,
        field_size: Union[int, Tuple[int, int, int]] = 32,
        latent_dim: int = 128,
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
        epsilon: Optional[float] = None,
        max_memories: int = 100,
        beta_gravity: float = 0.3,
        crystallize_energy_threshold: float = 0.8,
        crystallize_activity_threshold: float = 0.05,
        **kwargs
    ):
        self.vocab_size = vocab_size
        self.latent_dim = latent_dim
        self.cycles = cycles
        self.wormhole_interval = wormhole_interval
        self.alpha = alpha
        self.damping = damping
        self.e_min = e_min
        self.metabolic_rate = metabolic_rate
        self.beta = beta
        self.gamma = gamma
        self.lam = lam
        self.decay_rate = decay_rate
        self.epsilon = epsilon
        self.max_memories = max_memories
        self.beta_gravity = beta_gravity
        self.crystallize_energy_threshold = crystallize_energy_threshold
        self.crystallize_activity_threshold = crystallize_activity_threshold
        
        if isinstance(field_size, int):
            self.field_size = (field_size, field_size, field_size)
        else:
            self.field_size = tuple(field_size)
            
        # Store any custom parameters
        self.additional_params = kwargs

    def to_dict(self) -> Dict[str, Any]:
        """Converts configuration to dictionary."""
        config_dict = {
            "vocab_size": self.vocab_size,
            "field_size": self.field_size,
            "latent_dim": self.latent_dim,
            "cycles": self.cycles,
            "wormhole_interval": self.wormhole_interval,
            "alpha": self.alpha,
            "damping": self.damping,
            "e_min": self.e_min,
            "metabolic_rate": self.metabolic_rate,
            "beta": self.beta,
            "gamma": self.gamma,
            "lam": self.lam,
            "decay_rate": self.decay_rate,
            "epsilon": self.epsilon,
            "max_memories": self.max_memories,
            "beta_gravity": self.beta_gravity,
            "crystallize_energy_threshold": self.crystallize_energy_threshold,
            "crystallize_activity_threshold": self.crystallize_activity_threshold
        }
        config_dict.update(self.additional_params)
        return config_dict

    def save(self, file_path: str):
        """Saves configuration to a JSON file."""
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, file_path: str) -> "SpatialWaveConfig":
        """Loads configuration from a JSON file."""
        with open(file_path, "r", encoding="utf-8") as f:
            config_dict = json.load(f)
        return cls(**config_dict)
