import torch

def get_best_device() -> str:
    """Returns 'cuda' if CUDA GPU is available, else 'cpu'."""
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
