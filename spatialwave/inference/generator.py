import torch
from typing import Optional, Union
from spatialwave.tokenizer.basic_tokenizer import BasicTokenizer
from spatialwave.models.swt import SpatialWaveModel

class TextGenerator:
    """
    High-level generator class wrapping raw token generation.
    Handles text encoding, generation, and decoding.
    """
    def __init__(self, model: SpatialWaveModel, tokenizer: BasicTokenizer, device: str = "cpu"):
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.device = torch.device(device)

    def generate(
        self,
        prompt: str,
        max_tokens: int = 50,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        skip_special_tokens: bool = True
    ) -> str:
        """
        Generates text continuation from a prompt string.
        
        Args:
            prompt: Text prompt to continue.
            max_tokens: Maximum number of new tokens to generate.
            temperature: Sampling temperature.
            top_k: Top-k filtering threshold.
            top_p: Top-p (nucleus) filtering threshold.
            skip_special_tokens: Whether to remove special tokens like BOS/EOS from the output.
            
        Returns:
            Decoded generated text string.
        """
        self.model.eval()
        
        # Encode prompt
        input_ids = self.tokenizer.encode(prompt, add_bos=True, add_eos=False)
        input_tensor = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        
        # Generate token IDs
        generated_ids = self.model.generate(
            input_tensor,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=self.tokenizer.eos_id
        )
        
        # Decode token IDs
        # generated_ids is [1, prompt_len + generated_len]
        decoded_text = self.tokenizer.decode(generated_ids[0].tolist(), skip_special=skip_special_tokens)
        return decoded_text
