"""Run two writes and resume from the last state, without a model download."""

import torch

from memdelta import MemDelta

torch.manual_seed(42)
memory = MemDelta().eval()
events = torch.randn(3, 1, 36, 1, 8, 512)
with torch.inference_mode():
    state = memory(events[:2])
    restored = state.clone()
    updated, pi = memory.step(restored, events[2])
    torch.testing.assert_close(updated, memory(events))
print(f"State: {tuple(updated.shape)} | Mean write weight: {pi.mean():.3f}")
