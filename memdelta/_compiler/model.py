# Adapted from Quark-Medical/RPMem (9b73f99e7ed4) under Apache-2.0.
# See NOTICE and licenses/RPMem-Apache-2.0.txt for upstream attribution.

"""Standalone single-session compiler and LoRA adapter readout model."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Optional

import torch
import torch.nn as nn
from torch import Tensor
from transformers import AutoTokenizer

from memdelta._compiler.compat import load_compiler_checkpoint
from memdelta._compiler.config import RPMemConfig
from memdelta._compiler.encoder.ctx_encoder import PerLayerActivations
from memdelta._compiler.encoder.perceiver import Perceiver
from memdelta._compiler.encoder.perceiver_config import PerceiverBlockConfig
from memdelta._compiler.head.hypernet_head import HyperLoRAHead
from memdelta._compiler.lora.injection import apply_lora, patch_for_training, reset_lora_hooks
from memdelta._compiler.lora.merger import combine_lora
from memdelta._compiler.model_compat import load_generation_model


def _build_perceiver(config: RPMemConfig) -> Perceiver:
    pc = config.perceiver
    encoder_cfg = PerceiverBlockConfig(
        input_size=pc.input_size,
        hidden_size=pc.hidden_size,
        n_latents=pc.n_latent_queries,
        num_blocks=pc.encoder_num_blocks,
        num_self_attn_per_block=pc.encoder_num_self_attn_per_block,
        shared_weights=False,
        intermediate_size_factor=4,
        n_heads=pc.num_attention_heads,
        head_dim=pc.hidden_size // pc.num_attention_heads,
        num_key_value_heads=pc.num_key_value_heads,
    )
    n_output_queries = config.head.n_modules * config.head.r
    decoder_cfg = PerceiverBlockConfig(
        input_size=pc.hidden_size,
        hidden_size=pc.hidden_size,
        n_latents=n_output_queries,
        num_blocks=1,
        num_self_attn_per_block=0,
        shared_weights=False,
        intermediate_size_factor=4,
        n_heads=pc.num_attention_heads,
        head_dim=pc.hidden_size // pc.num_attention_heads,
        num_key_value_heads=pc.num_key_value_heads,
    )
    return Perceiver(
        encoder_config=encoder_cfg,
        decoder_config=decoder_cfg,
        num_layers=config.n_layers,
        num_modules=config.head.n_modules,
        lora_r=config.head.r,
        per_rank_gen=True,
        layer_to_layer=True,
    )


def _checkpoint_config(state_dict: dict[str, Any]) -> RPMemConfig:
    cfg = state_dict.get("config")
    if isinstance(cfg, RPMemConfig):
        return cfg
    if isinstance(cfg, dict):
        return RPMemConfig.from_dict(cfg)
    raise ValueError("Expected a compiler checkpoint with a valid config")


class CompilerModel(nn.Module):
    """Frozen single-session compiler (ModernBERT + Perceiver) + LoRA decoder + base LLM."""

    def __init__(
        self,
        config: RPMemConfig,
        base_model: nn.Module,
        ctx_encoder: nn.Module,
        perceiver: nn.Module,
        head: HyperLoRAHead,
    ):
        super().__init__()
        self.config = config
        self.base_model = base_model
        self.ctx_encoder = ctx_encoder
        self.perceiver = perceiver
        self.head = head
        self._tokenizer = None
        self._ctx_tokenizer = None
        patch_for_training(
            self.base_model,
            config.layer_indices,
            config.lora.target_modules,
            config.lora.lora_dropout,
            config.lora.lora_alpha,
        )

    @property
    def device(self) -> torch.device:
        return next(self.base_model.parameters()).device

    def _load_hypernet_weights(self, state_dict: dict[str, Any]) -> None:
        perceiver_sd: dict[str, Tensor] = {}
        head_sd: dict[str, Tensor] = {}
        for k, v in state_dict.items():
            if not isinstance(v, Tensor):
                continue
            if k.startswith("_orig_mod."):
                k = k[len("_orig_mod.") :]
            if k.startswith("aggregator."):
                perceiver_sd[k[len("aggregator.") :]] = v
            elif k.startswith("perceiver."):
                perceiver_sd[k[len("perceiver.") :]] = v
            elif k.startswith("head."):
                head_sd[k[len("head.") :]] = v
            elif k.startswith(("layers.", "bias_A.", "bias_B.", "scaler_A.", "scaler_B.")):
                head_sd[k] = v

        if perceiver_sd:
            self.perceiver.load_state_dict(perceiver_sd, strict=True)
        if head_sd:
            self.head.load_state_dict(head_sd, strict=True)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        device: str = "cuda",
        use_flash_attn: bool = False,
        base_model_path: Optional[str] = None,
        ctx_encoder_path: Optional[str] = None,
    ) -> "CompilerModel":
        """Load a frozen single-session compiler checkpoint for inference or writer training."""
        state_dict = load_compiler_checkpoint(checkpoint_path)
        config = _checkpoint_config(state_dict)

        model_path = base_model_path or config.base_model_name
        config.base_model_name = model_path
        base_model = load_generation_model(model_path, use_flash_attn=use_flash_attn)
        base_model.requires_grad_(False)

        encoder_path = ctx_encoder_path or config.ctx_encoder_model_name
        config.ctx_encoder_model_name = encoder_path
        ctx_encoder = PerLayerActivations(encoder_path, num_target_layers=config.n_layers)
        ctx_encoder.requires_grad_(False)

        perceiver = _build_perceiver(config)
        head = HyperLoRAHead(config.head)

        model = cls(config, base_model, ctx_encoder, perceiver, head)
        model._load_hypernet_weights(state_dict)
        return model.to(device).requires_grad_(False).eval()

    def get_tokenizer(self):
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.config.base_model_name)
        return self._tokenizer

    def get_ctx_tokenizer(self):
        if self._ctx_tokenizer is None:
            self._ctx_tokenizer = AutoTokenizer.from_pretrained(self.config.ctx_encoder_model_name)
        return self._ctx_tokenizer

    @torch.no_grad()
    def encode_session(self, text: str, max_tokens: int = 4096) -> Tensor:
        """Encode one session into a latent tensor of shape [1, n_layers, n_modules, r, d_latent]."""
        if not text.strip() or max_tokens < 1:
            raise ValueError("session text must be nonempty and max_tokens positive")
        tokenizer = self.get_ctx_tokenizer()
        tokens = tokenizer.encode(text, add_special_tokens=True)
        reader_length = len(self.get_tokenizer().encode(text, add_special_tokens=False))
        if max(len(tokens), reader_length) > max_tokens:
            raise ValueError(
                f"session exceeds token budget {max_tokens}; split it before encoding "
                f"(encoder={len(tokens)}, reader={reader_length})"
            )

        input_ids = torch.tensor([tokens], device=self.device)
        attn_mask = torch.ones_like(input_ids)

        autocast = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if self.device.type == "cuda"
            else nullcontext()
        )
        with autocast:
            ctx_features = self.ctx_encoder(input_ids=input_ids, attention_mask=attn_mask)
            lora_emb, _ = self.perceiver(ctx_features, attn_mask, None)

        return lora_emb

    def apply_memory(self, merged_emb: Tensor) -> None:
        """Decode merged latent state into LoRA weights and attach them to the base reader."""
        if merged_emb.ndim != 5 or merged_emb.shape[0] != 1:
            raise ValueError(
                "apply_memory expects one memory with shape [1, layers, modules, rank, latent]"
            )
        parameter = next(self.head.parameters())
        lora_dict = self.head(merged_emb.to(device=parameter.device, dtype=parameter.dtype))
        n_qs = torch.tensor([1], device=self.device)
        lora_combined = combine_lora(
            lora_dict,
            n_qs,
            lora_bias=self.head.get_head_bias() if self.config.head.use_bias else None,
        )
        apply_lora(self.base_model, self.config.layer_indices, lora_combined, n_qs)

    def reset(self) -> None:
        """Remove all attached LoRA hooks from the base reader."""
        reset_lora_hooks(
            self.base_model,
            self.config.layer_indices,
            self.config.lora.target_modules,
            lora_dropout=self.config.lora.lora_dropout,
            lora_alpha=self.config.lora.lora_alpha,
        )

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 256, **kwargs) -> str:
        """Generate one non-thinking chat response conditioned on the active memory adapter."""
        if kwargs.get("num_beams", 1) != 1 or kwargs.get("num_return_sequences", 1) != 1:
            raise ValueError("CompilerModel.generate supports one sequence without beam expansion")
        tokenizer = self.get_tokenizer()
        messages = [{"role": "user", "content": prompt}]
        try:
            rendered = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(self.device)
        kwargs.setdefault("do_sample", False)
        kwargs.setdefault("num_beams", 1)
        kwargs.setdefault("num_return_sequences", 1)
        outputs = self.base_model.generate(**inputs, max_new_tokens=max_new_tokens, **kwargs)
        new_tokens = outputs[0][inputs["input_ids"].shape[1] :]
        return tokenizer.decode(new_tokens, skip_special_tokens=True)
