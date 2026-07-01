import unittest
import torch
from spatialwave.field.spatial_field import SpatialField
from spatialwave.layers.propagation import LocalPropagationLayer
from spatialwave.layers.resonance import ResonanceLayer
from spatialwave.layers.wormhole import WormholeLayer

class TestCausalLayers(unittest.TestCase):
    def setUp(self):
        self.grid_size = (4, 4, 4)
        self.latent_dim = 8
        self.field = SpatialField(self.grid_size, self.latent_dim)
        self.field.initialize(batch_size=2, device=torch.device("cpu"))
        
        # Inject some random items to make activity scores non-zero
        coords = torch.tensor([[0, 0, 0], [1, 1, 1]], dtype=torch.long)
        embeddings = torch.randn(2, 2, self.latent_dim)
        self.field.inject(coords, embeddings)

    def test_propagation_causal_mask(self):
        layer = LocalPropagationLayer(self.latent_dim, self.grid_size)
        
        # Check causal mask shape
        self.assertEqual(layer.causal_mask.shape, (1, 1, 3, 3, 3))
        
        # Verify the mask is actually causal (offset rx + ry*X + rz*X*Y > 0 must be 0)
        mask = layer.causal_mask[0, 0]
        X, Y, _ = self.grid_size
        
        for dz in range(3):
            for dy in range(3):
                for dx in range(3):
                    rz = dz - 1
                    ry = dy - 1
                    rx = dx - 1
                    offset = rx + ry * X + rz * X * Y
                    if offset > 0:
                        self.assertEqual(mask[dz, dy, dx].item(), 0.0)
                    else:
                        self.assertEqual(mask[dz, dy, dx].item(), 1.0)
                        
        # Forward pass checks: returns 5 variables
        new_amp, new_freq, new_phase_angle, new_phase_offset, new_energy = layer(self.field)
        self.assertEqual(new_amp.shape, self.field.amplitude.shape)
        self.assertEqual(new_freq.shape, self.field.frequency.shape)
        self.assertEqual(new_phase_angle.shape, self.field.phase_angle.shape)
        self.assertEqual(new_phase_offset.shape, self.field.phase_offset.shape)
        self.assertEqual(new_energy.shape, self.field.energy.shape)

    def test_resonance_layer(self):
        layer = ResonanceLayer(self.latent_dim)
        new_amp, new_energy, new_activity = layer(self.field)
        
        self.assertEqual(new_amp.shape, self.field.amplitude.shape)
        self.assertEqual(new_energy.shape, self.field.energy.shape)
        self.assertEqual(new_activity.shape, self.field.activity_score.shape)

    def test_wormhole_layer(self):
        layer = WormholeLayer(self.latent_dim, min_k=4)
        new_amp = layer(self.field)
        
        self.assertEqual(new_amp.shape, self.field.amplitude.shape)

if __name__ == "__main__":
    unittest.main()
