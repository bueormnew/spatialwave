import unittest
import tempfile
import os
from spatialwave.tokenizer.basic_tokenizer import BasicTokenizer

class TestBasicTokenizer(unittest.TestCase):
    def setUp(self):
        self.texts = [
            "Hola mundo",
            "El Spatial Wave Transformer es genial.",
            "Hola de nuevo, mundo."
        ]
        self.tokenizer = BasicTokenizer(lowercase=True)
        self.tokenizer.fit(self.texts)

    def test_vocab_building(self):
        self.assertIn("hola", self.tokenizer.vocab)
        self.assertIn("mundo", self.tokenizer.vocab)
        self.assertIn("transformer", self.tokenizer.vocab)
        self.assertEqual(self.tokenizer.vocab["<PAD>"], 0)

    def test_max_vocab_size_includes_special_tokens(self):
        tokenizer = BasicTokenizer(lowercase=True)
        tokenizer.fit(self.texts, max_vocab_size=8)
        self.assertLessEqual(tokenizer.vocab_size, 8)
        self.assertEqual(len(BasicTokenizer.SPECIAL_TOKENS), 5)

    def test_encode_decode(self):
        text = "Hola mundo transformer"
        encoded = self.tokenizer.encode(text, add_bos=True, add_eos=True)
        
        # Verify BOS and EOS
        self.assertEqual(encoded[0], self.tokenizer.bos_id)
        self.assertEqual(encoded[-1], self.tokenizer.eos_id)
        
        decoded = self.tokenizer.decode(encoded, skip_special=True)
        self.assertEqual(decoded, "hola mundo transformer")

    def test_serialization(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = os.path.join(tmpdir, "tokenizer.json")
            self.tokenizer.save(file_path)
            
            loaded_tokenizer = BasicTokenizer.from_file(file_path)
            self.assertEqual(loaded_tokenizer.vocab, self.tokenizer.vocab)
            self.assertEqual(loaded_tokenizer.lowercase, self.tokenizer.lowercase)
            
            text = "hola mundo"
            self.assertEqual(
                loaded_tokenizer.encode(text),
                self.tokenizer.encode(text)
            )

if __name__ == "__main__":
    unittest.main()
