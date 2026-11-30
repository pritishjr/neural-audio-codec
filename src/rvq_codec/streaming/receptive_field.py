from collections.abc import Sequence


def compute_receptive_field(layers: Sequence[tuple[int, int, int]]) -> int:
    """Compute strided causal receptive field: 1 + sum_l (k_l - 1) * d_l * prod_{i < l} s_i.

    Each layer entry is (kernel_size, dilation, stride).
    """
    rf = 1
    cumulative_stride = 1
    for kernel_size, dilation, stride in layers:
        if kernel_size < 1 or dilation < 1 or stride < 1:
            raise ValueError(
                f"kernel_size, dilation, and stride must be >= 1, "
                f"got ({kernel_size}, {dilation}, {stride})"
            )
        rf += (kernel_size - 1) * dilation * cumulative_stride
        cumulative_stride *= stride
    return rf


def encoder_receptive_field(
    strides: Sequence[int] = (2, 4, 5, 8),
    dilations: Sequence[int] = (1, 3, 9),
    init_kernel: int = 7,
    final_kernel: int = 3,
) -> int:
    """Compute the exact encoder receptive field in input samples for a codec config."""
    layers: list[tuple[int, int, int]] = [(init_kernel, 1, 1)]
    for s in strides:
        for d in dilations:
            layers.append((3, d, 1))
            layers.append((1, 1, 1))
        layers.append((2 * s, 1, s))
    layers.append((final_kernel, 1, 1))
    return compute_receptive_field(layers)
