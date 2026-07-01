import torch
import torch.nn as nn
import torch.nn.functional as F

class WormholeLayer(nn.Module):
    """
    Implements Distance-Penalized Energy Compatibility Routing.
    Replaces MultiheadAttention with physical energy-similarity routing.
    """
    def __init__(self, latent_dim: int, lam: float = 4.0, k_fraction: float = 0.05, min_k: int = 4):
        """
        Args:
            latent_dim: Latent dimension D.
            lam: Distance decay scale lambda.
            k_fraction: Fraction of total cells selected as wormholes.
            min_k: Minimum number of wormhole endpoints.
        """
        super().__init__()
        self.latent_dim = latent_dim
        self.lam = lam
        self.k_fraction = k_fraction
        self.min_k = min_k
        
        # Routing feed-forward update network
        self.ffn = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * 2),
            nn.GELU(),
            nn.Linear(latent_dim * 2, latent_dim)
        )
        self.layer_norm = nn.LayerNorm(latent_dim)

    def forward(self, field) -> torch.Tensor:
        """
        Updates the field amplitude states via causal wormhole compatibility routing.
        
        Returns:
            Updated amplitude tensor of shape [B, X, Y, Z, D].
        """
        B, X, Y, Z, D = field.amplitude.shape
        N = X * Y * Z
        device = field.amplitude.device
        
        # 1. Determine K (number of wormhole endpoints)
        K = max(int(N * self.k_fraction), self.min_k)
        K = min(K, N)
        
        # Flatten spatial dimensions
        activity_flat = field.activity_score.view(B, N)
        amplitude_flat = field.amplitude.view(B, N, D)
        energy_flat = field.energy.view(B, N)
        
        # Get top-K active cells
        _, indices = torch.topk(activity_flat, k=K, dim=-1)
        
        # Enforce causality: sort indices in ascending order
        indices_sorted, _ = torch.sort(indices, dim=-1) # [B, K]
        
        # 2. Reconstruct 3D coordinates of sorted indices to calculate distance
        x = indices_sorted % X
        y = torch.div(indices_sorted, X, rounding_mode="floor") % Y
        z = torch.div(indices_sorted, X * Y, rounding_mode="floor") % Z
        coords_3d = torch.stack([x, y, z], dim=-1).float() # [B, K, 3]
        
        # Compute pairwise Euclidean distances d_ij: [B, K, K]
        d_ij = torch.cdist(coords_3d, coords_3d)
        
        # 3. Gather state values and energies
        # Gather amplitude states
        gather_indices = indices_sorted.unsqueeze(-1).expand(-1, -1, D)
        active_states = torch.gather(amplitude_flat, 1, gather_indices) # [B, K, D]
        
        # Gather energies
        active_energies = torch.gather(energy_flat, 1, indices_sorted) # [B, K]
        
        # 4. Compute Compatibility Weight matrix W_ij: [B, K, K]
        # Cosine similarity between states
        active_states_norm = F.normalize(active_states, p=2, dim=-1)
        cosine_sim = torch.bmm(active_states_norm, active_states_norm.transpose(1, 2))
        
        # Energy product E_i * E_j
        energy_prod = torch.bmm(active_energies.unsqueeze(-1), active_energies.unsqueeze(1))
        
        # Spatial distance penalty e^(-d/lambda)
        spatial_penalty = torch.exp(-d_ij / self.lam)
        
        # Combined weight
        W = cosine_sim * energy_prod * spatial_penalty
        
        # 5. Enforce Causality: apply lower-triangular causal mask
        causal_mask = torch.triu(torch.full((K, K), float("-inf"), device=device), diagonal=1)
        W = W + causal_mask.unsqueeze(0)
        
        # Softmax over source index (dim 2)
        alpha = F.softmax(W, dim=-1)
        alpha = torch.nan_to_num(alpha, nan=0.0) # Handle boundary cases
        
        # 6. Route and project
        routed = torch.bmm(alpha, active_states) # [B, K, D]
        updated_active = active_states + self.ffn(self.layer_norm(routed))
        
        # 7. Scatter back into flat amplitude tensor
        updated_amplitude_flat = torch.scatter(amplitude_flat, 1, gather_indices, updated_active)
        
        return updated_amplitude_flat.view(B, X, Y, Z, D)
