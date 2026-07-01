import unittest
import torch
from spatialwave.field.spatial_field import SpatialField

class TestSpatialField(unittest.TestCase):
    def setUp(self):
        self.size = (8, 8, 8)
        self.latent_dim = 16
        self.field = SpatialField(self.size, self.latent_dim)
        self.device = torch.device("cpu")
        self.field.initialize(batch_size=2, device=self.device)

    def test_dimensions(self):
        self.assertEqual(self.field.X, 8)
        self.assertEqual(self.field.Y, 8)
        self.assertEqual(self.field.Z, 8)
        self.assertEqual(self.field.amplitude.shape, (2, 8, 8, 8, 16))
        self.assertEqual(self.field.frequency.shape, (2, 8, 8, 8, 16))
        self.assertEqual(self.field.phase_angle.shape, (2, 8, 8, 8, 16))
        self.assertEqual(self.field.phase_offset.shape, (2, 8, 8, 8, 16))

    def test_inject_and_extract(self):
        coords = torch.tensor([
            [0, 0, 0],
            [1, 2, 3]
        ], dtype=torch.long)
        
        embeddings = torch.randn(2, 2, self.latent_dim)
        self.field.inject(coords, embeddings)
        
        # Verify energy set
        self.assertEqual(self.field.energy[0, 0, 0, 0].item(), 1.0)
        self.assertEqual(self.field.energy[0, 1, 2, 3].item(), 1.0)
        
        # Extract states (initial phase is 0, so sin(0) = 0. We mock phase to check get_state/extract)
        # H_t = amplitude * sin(theta + phi)
        # Let's set phase_offset to pi/2 so sin(pi/2) = 1.0, and H_t should equal amplitude!
        self.field.phase_offset.fill_(3.14159265 / 2.0)
        
        extracted = self.field.extract(coords)
        self.assertTrue(torch.allclose(extracted, embeddings, atol=1e-4))

    def test_decay(self):
        coords = torch.tensor([[0, 0, 0]], dtype=torch.long)
        embeddings = torch.ones(2, 1, self.latent_dim)
        self.field.inject(coords, embeddings, energy_val=1.0)
        
        self.field.decay(0.9)
        self.assertAlmostEqual(self.field.energy[0, 0, 0, 0].item(), 0.9)
        self.assertAlmostEqual(self.field.activity_score[0, 0, 0, 0].item(), 0.9)

if __name__ == "__main__":
    unittest.main()
