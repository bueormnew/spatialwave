import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Union, Optional
import json

from spatialwave.field.spatial_field import SpatialField
from spatialwave.models.engine import IterativeReasoningEngine

class SpatialWaveModel(nn.Module):
    """
    The Spatial Wave Transformer (SWT) main model.
    Binds token embeddings, the 3D SpatialField, the IterativeReasoningEngine,
    an associative MemoryBank, and a Language Modeling output head.
    """
    def __init__(
        self,
        vocab_size: int,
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
        crystallize_activity_threshold: float = 0.05
    ):
        """
        Args:
            vocab_size: Size of the vocabulary.
            field_size: Size of the 3D volume.
            latent_dim: Latent dimension D.
            cycles: Maximum reasoning cycles.
            wormhole_interval: Frequency of wormholes (runs every N cycles).
            alpha: Energy diffusion rate.
            damping: Amplitude damping (friction).
            e_min: Energy dormancy threshold.
            metabolic_rate: Baseline metabolism.
            beta: Resonance energy scale.
            gamma: Operational energy cost.
            lam: Wormhole spatial penalty scale.
            decay_rate: Decay rate for energy/activity.
            epsilon: Convergence threshold for stopping.
            max_memories: Size limit of the persistent MemoryBank.
            beta_gravity: Attraction scale factor.
            crystallize_energy_threshold: Minimum cell energy required to store a memory crystal.
            crystallize_activity_threshold: Maximum activity delta for a cell to be considered stable.
        """
        super().__init__()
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
        
        # Convert field_size to Tuple[int, int, int]
        if isinstance(field_size, int):
            self.field_size = (field_size, field_size, field_size)
        else:
            self.field_size = field_size
            
        # Embedding and Head layers
        self.token_embeddings = nn.Embedding(vocab_size, latent_dim)
        self.field = SpatialField(self.field_size, latent_dim)
        
        self.engine = IterativeReasoningEngine(
            latent_dim=latent_dim,
            grid_size=self.field_size,
            cycles=cycles,
            wormhole_interval=wormhole_interval,
            alpha=alpha,
            damping=damping,
            e_min=e_min,
            metabolic_rate=metabolic_rate,
            beta=beta,
            gamma=gamma,
            lam=lam,
            decay_rate=decay_rate,
            epsilon=epsilon
        )
        
        self.lm_head = nn.Linear(latent_dim, vocab_size)
        
        # Memory crystallization projections
        self.key_proj = nn.Linear(latent_dim, latent_dim)
        self.value_proj = nn.Linear(latent_dim, latent_dim)
        
        # Persistent MemoryBank buffers
        self.register_buffer("memory_keys", torch.zeros((max_memories, latent_dim)))
        self.register_buffer("memory_values", torch.zeros((max_memories, latent_dim)))
        self.register_buffer("memory_coords", torch.zeros((max_memories, 3), dtype=torch.long))
        self.register_buffer("memory_active", torch.zeros((max_memories,), dtype=torch.bool))
        self.register_buffer("memory_count", torch.tensor(0, dtype=torch.long))

    def _get_coords(self, sequence_length: int, device: torch.device) -> torch.Tensor:
        X, Y, Z = self.field_size
        capacity = X * Y * Z
        if sequence_length > capacity:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds spatial field capacity {capacity}."
            )
        i = torch.arange(sequence_length, device=device, dtype=torch.long)
        x = i % X
        y = torch.div(i, X, rounding_mode="floor") % Y
        z = torch.div(i, X * Y, rounding_mode="floor") % Z
        return torch.stack([x, y, z], dim=-1)

    def recall_memories(self, embeddings: torch.Tensor, coords: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Queries the MemoryBank and applies novelty-scaled gravitational attraction.
        
        Returns:
            Tuple of (updated_embeddings, familiarity_scores).
        """
        B, L, D = embeddings.shape
        device = embeddings.device
        
        # If no active memories, bypass recall
        if not self.memory_active.any():
            return embeddings, torch.zeros((B, L), device=device)
            
        # Get active memories
        active_mask = self.memory_active
        keys = self.memory_keys[active_mask] # [M_active, D]
        values = self.memory_values[active_mask] # [M_active, D]
        m_coords = self.memory_coords[active_mask].float() # [M_active, 3]
        
        # Normalize for cosine similarity calculation
        keys_norm = F.normalize(keys, p=2, dim=-1) # [M_active, D]
        emb_norm = F.normalize(embeddings, p=2, dim=-1) # [B, L, D]
        
        # Pairwise Cosine Similarity: [B, L, M_active]
        similarity = torch.bmm(
            emb_norm,
            keys_norm.unsqueeze(0).expand(B, -1, -1).transpose(1, 2)
        )
        
        # Pairwise distance penalty between coords [L, 3] and m_coords [M_active, 3]: [L, M_active]
        dist = torch.cdist(coords.float().unsqueeze(0), m_coords.unsqueeze(0)).squeeze(0)
        dist_penalty = torch.exp(-dist / 4.0) # Gravity decay scale
        
        # Familiarity score η_i (max similarity to any key): [B, L]
        familiarity, _ = torch.max(similarity, dim=-1)
        familiarity = torch.relu(familiarity) # Clamp to positive
        
        # Gravity attraction weights: scale similarity by distance penalty
        attraction_weights = similarity * dist_penalty.unsqueeze(0)
        attraction_weights = F.softmax(attraction_weights, dim=-1)
        attraction_weights = torch.nan_to_num(attraction_weights, nan=0.0)
        
        # Weighted values sum: [B, L, D]
        attraction_values = torch.bmm(
            attraction_weights,
            values.unsqueeze(0).expand(B, -1, -1)
        )
        
        # Novelty gating: pull = familiarity * attraction_values
        pull = familiarity.unsqueeze(-1) * attraction_values
        
        # Warp the states
        updated_embeddings = embeddings + self.beta_gravity * pull
        
        return updated_embeddings, familiarity

    def crystallize(self, field, coords: torch.Tensor):
        """
        Extracts stable, high-energy states and saves them as memory crystals.
        """
        B = field.amplitude.shape[0]
        L = coords.shape[0]
        
        # Get instantaneous wave state
        h = field.get_state() # [B, X, Y, Z, D]
        
        # If MemoryBank is disabled (max_memories=0), skip crystallization entirely
        if self.max_memories == 0:
            return

        for b in range(B):
            for i in range(L):
                x, y, z = coords[i, 0], coords[i, 1], coords[i, 2]
                energy = field.energy[b, x, y, z].item()
                activity = field.activity_score[b, x, y, z].item()
                
                if (
                    energy > self.crystallize_energy_threshold
                    and activity < self.crystallize_activity_threshold
                ):
                    state_vec = h[b, x, y, z]
                    
                    # Project keys and values
                    key = self.key_proj(state_vec)
                    value = self.value_proj(state_vec)
                    
                    # FIFO write to buffer
                    ptr = self.memory_count.item() % self.max_memories
                    self.memory_keys[ptr] = key.detach()
                    self.memory_values[ptr] = value.detach()
                    self.memory_coords[ptr] = coords[i].detach()
                    self.memory_active[ptr] = True
                    self.memory_count += 1

    def compute_losses(self, out_states: torch.Tensor, energy_history: list) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Computes resonance consistency and energy conservation penalties.
        """
        # 1. Resonance Consistency Loss
        B, L, D = out_states.shape
        if L > 1:
            h_norm = F.normalize(out_states, p=2, dim=-1)
            h_i = h_norm[:, :-1, :]
            h_next = h_norm[:, 1:, :]
            cos_sim = torch.sum(h_i * h_next, dim=-1) # [B, L-1]
            res_loss = torch.mean(1.0 - cos_sim)
        else:
            res_loss = torch.tensor(0.0, device=out_states.device)
            
        # 2. Energy Conservation Loss
        if len(energy_history) > 1:
            energy_t = torch.stack(energy_history) # [C]
            diff = torch.abs(energy_t[1:] - energy_t[:-1])
            cons_loss = torch.mean(diff)
        else:
            cons_loss = torch.tensor(0.0, device=out_states.device)
            
        return res_loss, cons_loss

    def forward(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """
        Forward pass with memory recall, wave engine reasoning, crystallization, and loss calculation.
        """
        B, L = input_ids.shape
        device = input_ids.device
        
        # 1. Embed tokens
        embeddings = self.token_embeddings(input_ids) # [B, L, D]
        coords = self._get_coords(L, device)
        
        # 2. Gravitational Memory Recall
        embeddings, familiarity = self.recall_memories(embeddings, coords)
        
        # 3. Reset SpatialField
        self.field.initialize(B, device, dtype=embeddings.dtype)
        
        # 4. Inject embeddings
        self.field.inject(coords, embeddings)
        
        # 5. Energy Reactivation (Boost initial energy based on memory familiarity)
        for b in range(B):
            self.field.energy[b, coords[:, 0], coords[:, 1], coords[:, 2]] += familiarity[b]
            
        # 6. Run reasoning loop
        engine_info = self.engine(self.field)
        
        # 7. Consolidate memory crystals
        self.crystallize(self.field, coords)
        
        # 8. Extract output states
        out_states = self.field.extract(coords) # [B, L, D]
        logits = self.lm_head(out_states) # [B, L, V]
        
        # 9. Compute multi-task losses
        res_loss, cons_loss = self.compute_losses(out_states, engine_info["energy_history"])
        engine_info["res_loss"]  = res_loss
        engine_info["cons_loss"] = cons_loss
        engine_info["crystals"]  = int(self.memory_active.sum().item())
        
        return logits, engine_info

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_tokens: int = 50,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        eos_token_id: Optional[int] = None
    ) -> torch.Tensor:
        """
        Generates text tokens autoregressively.
        """
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
            
        B, L = input_ids.shape
        device = input_ids.device
        current_ids = input_ids.clone()
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        
        for _ in range(max_tokens):
            logits, _ = self.forward(current_ids)
            next_token_logits = logits[:, -1, :]
            
            if temperature != 1.0:
                next_token_logits = next_token_logits / max(temperature, 1e-5)
                
            if top_k > 0:
                indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                next_token_logits[indices_to_remove] = float("-inf")
                
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                next_token_logits[indices_to_remove] = float("-inf")
                
            probs = F.softmax(next_token_logits, dim=-1)
            next_tokens = torch.multinomial(probs, num_samples=1)
            
            if eos_token_id is not None:
                next_tokens = torch.where(finished.unsqueeze(-1), torch.tensor(eos_token_id, device=device), next_tokens)
                finished = finished | (next_tokens.squeeze(-1) == eos_token_id)
                
            current_ids = torch.cat([current_ids, next_tokens], dim=-1)
            
            if finished.all():
                break
                
        return current_ids

    def save(self, file_path: str):
        """Saves configuration and state dict."""
        state = {
            "config": {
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
            },
            "state_dict": self.state_dict()
        }
        torch.save(state, file_path)

    @classmethod
    def load(cls, file_path: str, map_location: Optional[Union[str, torch.device]] = None) -> "SpatialWaveModel":
        """Loads model from state path."""
        state = torch.load(file_path, map_location=map_location)
        config = state["config"]
        model = cls(**config)
        model.load_state_dict(state["state_dict"])
        return model
