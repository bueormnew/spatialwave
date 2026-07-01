import unittest
import torch
import tempfile
import os
from spatialwave.models.swt import SpatialWaveModel

class TestSpatialWaveModel(unittest.TestCase):
    def setUp(self):
        self.vocab_size = 50
        self.model = SpatialWaveModel(
            vocab_size=self.vocab_size,
            field_size=8,
            latent_dim=16,
            cycles=2,
            wormhole_interval=1,
            max_memories=10
        )

    def test_forward_pass(self):
        input_ids = torch.randint(0, self.vocab_size, (2, 5)) # B=2, L=5
        logits, info = self.model(input_ids)
        
        self.assertEqual(logits.shape, (2, 5, self.vocab_size))
        self.assertEqual(info["cycles_run"], 2)
        self.assertIn("res_loss", info)
        self.assertIn("cons_loss", info)

    def test_generation(self):
        input_ids = torch.randint(0, self.vocab_size, (1, 3)) # B=1, L=3
        generated = self.model.generate(
            input_ids,
            max_tokens=4,
            temperature=0.8,
            top_k=5
        )
        
        self.assertEqual(generated.shape, (1, 7)) # Original 3 + 4 generated

    def test_save_load(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = os.path.join(tmpdir, "model.swt")
            self.model.save(file_path)
            
            loaded_model = SpatialWaveModel.load(file_path)
            self.assertEqual(loaded_model.vocab_size, self.model.vocab_size)
            self.assertEqual(loaded_model.latent_dim, self.model.latent_dim)
            self.assertEqual(loaded_model.cycles, self.model.cycles)
            
            # Check memory bank dimensions preserved
            self.assertEqual(loaded_model.memory_keys.shape, self.model.memory_keys.shape)
            
            # Check state dict values load cleanly
            for p1, p2 in zip(self.model.parameters(), loaded_model.parameters()):
                self.assertTrue(torch.allclose(p1, p2))

    def test_memory_crystallization(self):
        """Stable, high-energy cells should be stored as memory crystals."""
        coords = torch.tensor([[0, 0, 0], [1, 0, 0]], dtype=torch.long)
        self.model.field.initialize(batch_size=1, device=torch.device("cpu"))
        self.model.field.phase_offset.fill_(torch.pi / 2)
        self.model.field.amplitude[0, 0, 0, 0] = torch.randn(self.model.latent_dim)
        self.model.field.amplitude[0, 1, 0, 0] = torch.randn(self.model.latent_dim)
        self.model.field.energy[0, 0, 0, 0] = 1.0
        self.model.field.energy[0, 1, 0, 0] = 1.0
        self.model.field.activity_score[0, 0, 0, 0] = 0.01
        self.model.field.activity_score[0, 1, 0, 0] = 0.01

        self.model.crystallize(self.model.field, coords)

        total_crystals = self.model.memory_active.sum().item()
        self.assertEqual(total_crystals, 2)

    def test_sequence_length_cannot_exceed_field_capacity(self):
        input_ids = torch.randint(0, self.vocab_size, (1, 513))
        with self.assertRaises(ValueError):
            self.model(input_ids)

    def test_memory_recall_shapes(self):
        """Memory recall should return updated embeddings and familiarity scores of correct shapes."""
        # Force write a synthetic crystal
        self.model.memory_keys[0] = torch.randn(self.model.latent_dim)
        self.model.memory_values[0] = torch.randn(self.model.latent_dim)
        self.model.memory_coords[0] = torch.tensor([0, 0, 0])
        self.model.memory_active[0] = True
        self.model.memory_count = torch.tensor(1)
        
        embeddings = torch.randn(2, 4, self.model.latent_dim)
        coords = torch.tensor([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]])
        
        updated_emb, familiarity = self.model.recall_memories(embeddings, coords)
        
        self.assertEqual(updated_emb.shape, embeddings.shape)
        self.assertEqual(familiarity.shape, (2, 4))

    def test_multi_task_losses(self):
        """Forward pass should return non-negative resonance and conservation losses."""
        input_ids = torch.randint(0, self.vocab_size, (2, 6))
        _, info = self.model(input_ids)
        
        res_loss = info["res_loss"]
        cons_loss = info["cons_loss"]
        
        self.assertIsInstance(res_loss.item(), float)
        self.assertIsInstance(cons_loss.item(), float)
        self.assertGreaterEqual(res_loss.item(), 0.0)
        self.assertGreaterEqual(cons_loss.item(), 0.0)

    def test_energy_conservation_loss_differentiable(self):
        """Conservation loss must be part of the computation graph (has grad_fn)."""
        input_ids = torch.randint(0, self.vocab_size, (1, 4))
        _, info = self.model(input_ids)
        self.assertIsNotNone(info["cons_loss"].grad_fn)

if __name__ == "__main__":
    unittest.main()
