import random

import numpy as np


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (when installed) RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
    except ImportError:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
