import torch


def sample_num_active_stages(
    num_stages: int,
    *,
    enabled: bool = True,
    generator: torch.Generator | None = None,
) -> int:
    """Uniformly sample active RVQ stage count in [1, num_stages] for quantizer dropout."""
    if num_stages < 1:
        raise ValueError(f"num_stages must be >= 1, got {num_stages}")
    if not enabled or num_stages == 1:
        return num_stages
    return int(torch.randint(1, num_stages + 1, (1,), generator=generator).item())
