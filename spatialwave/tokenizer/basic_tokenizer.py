import json
import re
from typing import List, Dict, Optional, Union

class BasicTokenizer:
    """
    A simple, word-based tokenizer for text preprocessing.
    Supports special tokens, frequency-based vocabulary building, and serialization.
    """
    
    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    BOS_TOKEN = "<BOS>"
    EOS_TOKEN = "<EOS>"
    MASK_TOKEN = "<MASK>"

    SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN, MASK_TOKEN]

    def __init__(self, lowercase: bool = True):
        self.lowercase = lowercase
        self.vocab: Dict[str, int] = {}
        self.inverse_vocab: Dict[int, str] = {}
        self._initialize_vocab()

    def _initialize_vocab(self):
        """Initializes vocabulary with special tokens."""
        self.vocab = {token: idx for idx, token in enumerate(self.SPECIAL_TOKENS)}
        self.inverse_vocab = {idx: token for idx, token in enumerate(self.SPECIAL_TOKENS)}

    @property
    def pad_id(self) -> int:
        return self.vocab[self.PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.vocab[self.UNK_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.vocab[self.BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.vocab[self.EOS_TOKEN]

    @property
    def mask_id(self) -> int:
        return self.vocab[self.MASK_TOKEN]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def _tokenize(self, text: str) -> List[str]:
        """Splits text into words and punctuation tokens."""
        if self.lowercase:
            text = text.lower()
        # Regex to split on spaces and keep punctuation as separate tokens
        tokens = re.findall(r"\w+|[^\w\s]", text, re.UNICODE)
        return tokens

    def fit(self, texts: List[str], min_freq: int = 1, max_vocab_size: Optional[int] = None):
        """
        Builds vocabulary based on word frequency.
        
        Args:
            texts: List of text strings to learn the vocabulary from.
            min_freq: Minimum frequency for a word to be included in the vocabulary.
            max_vocab_size: Maximum size of the vocabulary (including special tokens).
        """
        self._initialize_vocab()
        
        freqs: Dict[str, int] = {}
        for text in texts:
            for token in self._tokenize(text):
                freqs[token] = freqs.get(token, 0) + 1

        # Sort tokens by frequency
        sorted_tokens = sorted(freqs.items(), key=lambda item: item[1], reverse=True)
        
        # Filter tokens
        filtered_tokens = [token for token, freq in sorted_tokens if freq >= min_freq and token not in self.vocab]
        
        # Limit vocabulary size if specified
        if max_vocab_size is not None:
            allowed_new_tokens = max_vocab_size - len(self.SPECIAL_TOKENS)
            filtered_tokens = filtered_tokens[:max(allowed_new_tokens, 0)]

        # Add to vocabulary
        for token in filtered_tokens:
            idx = len(self.vocab)
            self.vocab[token] = idx
            self.inverse_vocab[idx] = token

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        """
        Encodes a string into a list of token IDs.
        
        Args:
            text: Text to encode.
            add_bos: Whether to prepend the BOS token.
            add_eos: Whether to append the EOS token.
        """
        tokens = self._tokenize(text)
        ids = [self.vocab.get(token, self.unk_id) for token in tokens]
        
        if add_bos:
            ids.insert(0, self.bos_id)
        if add_eos:
            ids.append(self.eos_id)
            
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        """
        Decodes a list of token IDs back into a string.
        
        Args:
            ids: List of token IDs to decode.
            skip_special: Whether to omit special tokens like PAD, BOS, EOS, etc.
        """
        tokens = []
        for idx in ids:
            token = self.inverse_vocab.get(idx, self.UNK_TOKEN)
            if skip_special and token in self.SPECIAL_TOKENS:
                continue
            tokens.append(token)
            
        # Reconstruct string with basic spacing rules
        text = ""
        for i, token in enumerate(tokens):
            if i > 0 and not re.match(r"^[^\w\s]$", token) and not re.match(r"^['’]$", token):
                text += " "
            text += token
        return text

    def save(self, file_path: str):
        """Saves tokenizer state to a JSON file."""
        state = {
            "lowercase": self.lowercase,
            "vocab": self.vocab
        }
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)

    def load(self, file_path: str):
        """Loads tokenizer state from a JSON file."""
        with open(file_path, "r", encoding="utf-8") as f:
            state = json.load(f)
        
        self.lowercase = state["lowercase"]
        self.vocab = {str(k): int(v) for k, v in state["vocab"].items()}
        self.inverse_vocab = {int(v): str(k) for k, v in self.vocab.items()}

    @classmethod
    def from_file(cls, file_path: str) -> "BasicTokenizer":
        """Instantiates a BasicTokenizer and loads state from a file."""
        tokenizer = cls()
        tokenizer.load(file_path)
        return tokenizer
