"""Lossless state storage for a single history."""

import pytest
import torch

from memdelta.state import pack_state, unpack_state
from memdelta.writer import MemDelta


def test_default_packing_size_and_indices():
    index = torch.tensor([int(i * 22 / 36) for i in range(36)])
    features = torch.randn(1, 22, 1, 8, 512)
    state = features.index_select(1, index)
    packed = pack_state(state)
    assert packed.shape == (1, 22, 1, 8, 512)
    assert packed.untyped_storage().nbytes() == 352 * 1024
    assert torch.equal(packed, features)
    assert torch.equal(unpack_state(packed), state)


@pytest.mark.parametrize("reader,encoder", [(34, 22), (5, 3), (4, 4), (2, 5), (6, 1)])
def test_custom_depth_and_noncontiguous_input(reader, encoder):
    source = torch.randn(1, encoder, 1, 7, 2)
    selected = [int(i * encoder / reader) for i in range(reader)]
    state = source[:, selected].transpose(-1, -2)
    packed = pack_state(state, encoder_layers=encoder)
    assert packed.size(1) == min(reader, encoder)
    assert packed.is_contiguous()
    assert torch.equal(unpack_state(packed, reader_layers=reader), state)


def test_resume_matches_continuous_updates():
    model = MemDelta(8)
    events = torch.randn(3, 1, 3, 1, 2, 8)[:, :, [0, 0, 1, 1, 2]]
    expected = model(events)
    packed = pack_state(model(events[:2]), encoder_layers=3)
    resumed = model.update(unpack_state(packed, reader_layers=5), events[2])
    assert torch.equal(expected, resumed)


@pytest.mark.parametrize("value", [-0.0, 1e-12])
def test_inexact_pack_rejected(value):
    state = torch.zeros(1, 5, 1, 2, 8)
    state[0, 1, 0, 1, 1] = value
    with pytest.raises(ValueError, match="differing"):
        pack_state(state, encoder_layers=3)


@pytest.mark.parametrize("shape", [(5, 1, 2, 8), (2, 5, 1, 2, 8), (1, 5, 2, 2, 8), (1, 5, 1, 0, 8)])
def test_invalid_shapes(shape):
    for operation in (pack_state, unpack_state):
        with pytest.raises(ValueError, match="shape"):
            operation(torch.empty(shape))


def test_invalid_dtype_or_layer_count():
    state = torch.zeros(1, 5, 1, 2, 8)
    for operation in (pack_state, unpack_state):
        with pytest.raises(ValueError, match="float32"):
            operation(state.bfloat16())
        for n in (0, -1, 2.5, True):
            with pytest.raises(ValueError, match="positive integer"):
                operation(state, n)
    with pytest.raises(ValueError, match="more blocks"):
        unpack_state(state, reader_layers=4)
