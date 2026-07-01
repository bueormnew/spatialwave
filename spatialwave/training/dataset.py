import torch
from torch.utils.data import Dataset
from typing import List

class TextDataset(Dataset):
    """
    A PyTorch Dataset for autoregressive training.
    Tokenizes raw texts and splits them into fixed-length segments, padding where necessary.
    """
    def __init__(self, texts: List[str], tokenizer, max_seq_len: int = 64):
        """
        Args:
            texts: List of text strings.
            tokenizer: Tokenizer instance (e.g., BasicTokenizer).
            max_seq_len: Maximum sequence length (input will be max_seq_len - 1, output will be max_seq_len - 1).
        """
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.pad_id = tokenizer.pad_id
        
        self.examples = []
        for text in texts:
            # Add BOS and EOS tokens to mark sequence boundaries
            ids = tokenizer.encode(text, add_bos=True, add_eos=True)
            
            # Slice into chunks of max_seq_len
            # Each chunk needs to yield (input, target) where input and target are size max_seq_len - 1
            step = max_seq_len - 1
            for i in range(0, len(ids), step):
                chunk = ids[i : i + max_seq_len]
                if len(chunk) > 1:
                    self.examples.append(chunk)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        chunk = self.examples[idx]
        
        # Split into inputs and targets for next-token prediction
        input_ids = chunk[:-1]
        target_ids = chunk[1:]
        
        # Calculate padding
        target_len = self.max_seq_len - 1
        pad_len = target_len - len(input_ids)
        
        if pad_len > 0:
            input_ids = input_ids + [self.pad_id] * pad_len
            target_ids = target_ids + [self.pad_id] * pad_len
            
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(target_ids, dtype=torch.long)
