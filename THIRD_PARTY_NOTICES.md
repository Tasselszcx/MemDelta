# Third-party notices

MemDelta bundles inference components from [RPMem at 9b73f99](https://github.com/Quark-Medical/RPMem/tree/9b73f99e7ed45f67cf30bdb3ea8b0f5b4a745fc0) under the Apache License 2.0. The original NOTICE is included in NOTICE. The [upstream provenance record](https://github.com/Quark-Medical/RPMem/blob/9b73f99e7ed45f67cf30bdb3ea8b0f5b4a745fc0/THIRD_PARTY_NOTICES.md) identifies the additional components below.

MemDelta moves the retained compiler components into memdelta/_compiler, adjusts imports and checkpoint loading, and connects the single-session encoder and adapter readout to MemDelta's writer.

## Perceiver

memdelta/_compiler/encoder/perceiver.py incorporates the Idefics2 implementation distributed with Doc-to-LoRA. It retains the HuggingFace Inc. team copyright header (2024), local configuration, the PyTorch module interface, and an optional SDPA path. See licenses/RPMem-Apache-2.0.txt.

## Doc-to-LoRA

Portions of the bundled runtime derive from [Doc-to-LoRA](https://github.com/SakanaAI/Doc-to-LoRA). The complete MIT copyright and permission notice for those portions is included in licenses/Doc-to-LoRA-MIT.txt (Copyright (c) 2026 Sakana AI).

| MemDelta file under memdelta/_compiler | Doc-to-LoRA file under src/ctx_to_lora/modeling |
|---|---|
| encoder/perceiver.py | idefics2.py |
| head/layers.py | hypernet.py |
| head/hypernet_head.py | hypernet.py |
| lora/injection.py | lora_layer.py |
| lora/merger.py | lora_merger.py |
