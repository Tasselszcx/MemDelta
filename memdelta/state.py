"""Lossless packing of a single user's FP32 recurrent state for storage.

The compiler selects encoder blocks in order. When more reader layers than
encoder blocks are requested, several reader layers reuse the same features.
Restore the full state before the next write or adapter readout.
"""

import torch
from torch import Tensor


def _validate(state: Tensor, layers: int) -> None:
    if type(layers) is not int or layers < 1:
        raise ValueError("Layer count must be a positive integer")
    if state.ndim != 5 or state.shape[0] != 1 or state.shape[2] != 1 or min(state.shape) < 1:
        raise ValueError("Expected a single-user state with shape [1, layers, 1, slots, width]")
    if state.dtype != torch.float32:
        raise ValueError("Expected a float32 memory state")


def unpack_state(packed: Tensor, reader_layers: int = 36) -> Tensor:
    """Expand stored blocks to [1, reader_layers, 1, slots, width].

    Supply the original reader's layer count. The packed tensor alone does
    not distinguish different readers that use the same encoder.
    """
    _validate(packed, reader_layers)
    blocks = packed.size(1)
    if reader_layers < blocks:
        raise ValueError("A packed state cannot have more blocks than reader layers")
    indices = torch.arange(reader_layers, device=packed.device) * blocks // reader_layers
    return packed.index_select(1, indices)


def pack_state(state: Tensor, encoder_layers: int = 22) -> Tensor:
    """Keep one copy of each encoder block and reject any lossy packing.

    When the reader has fewer layers than the encoder, its selected encoder
    blocks are already distinct. In this case all reader layers are retained.
    """
    _validate(state, encoder_layers)
    layers = state.size(1)
    blocks = min(layers, encoder_layers)
    # The first layer mapped to block j is ceil(j * layers / blocks).
    first = (torch.arange(blocks, device=state.device) * layers + blocks - 1) // blocks
    packed = state.index_select(1, first)
    if blocks < layers:
        restored = unpack_state(packed, reader_layers=layers)
        # Compare the bits, including the sign of zero.
        if not torch.equal(restored.view(torch.int32), state.contiguous().view(torch.int32)):
            raise ValueError("Cannot pack differing states mapped to the same encoder block")
    return packed
