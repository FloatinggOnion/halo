"""LoRA target variants for Nemotron Transcribe adapter experiments."""

from peft import LoraConfig
from transcribe_smoke import MODEL, REVISION
from transformers import AutoConfig

ADAPTER_VARIANTS = ("q8", "qkvo16", "shared16", "audio16")

_ATTENTION_LAYERS = (5, 12, 19, 26, 33, 42)
_MOE_LAYERS = (1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51)
_ATTENTION_LAYER_PATTERN = "(?:" + "|".join(str(index) for index in _ATTENTION_LAYERS) + ")"
_MOE_LAYER_PATTERN = "(?:" + "|".join(str(index) for index in _MOE_LAYERS) + ")"
_LANGUAGE_Q = rf".*language_model\.layers\.{_ATTENTION_LAYER_PATTERN}\.mixer\.q_proj"
_LANGUAGE_ATTENTION = rf".*language_model\.layers\.{_ATTENTION_LAYER_PATTERN}\.mixer\.[qkvo]_proj"
_LANGUAGE_SHARED = rf".*language_model\.layers\.{_MOE_LAYER_PATTERN}\.mixer\.shared_experts\.(?:up|down)_proj"


def _audio_targets(model_config):
    if model_config is None:
        model_config = AutoConfig.from_pretrained(MODEL, revision=REVISION)
    try:
        layer_count = model_config.audio_config.asr_config.num_hidden_layers
    except AttributeError as error:
        raise ValueError("audio16 requires audio_config.asr_config.num_hidden_layers in the model config.") from error
    if not isinstance(layer_count, int) or isinstance(layer_count, bool) or layer_count < 2:
        raise ValueError("audio16 requires at least two ASR layers in the model config.")
    layers = "|".join(str(index) for index in range(layer_count - 2, layer_count))
    return (
        r".*(?:multi_modal_projector|audio_tower\.asr_encoder\.layers\."
        rf"(?:{layers})\.self_attn\.[qkvo]_proj)"
    )


def lora_config(variant, model_config=None):
    """Build the pinned LoRA configuration for one adapter variant."""
    if variant not in ADAPTER_VARIANTS:
        raise ValueError(f"Unknown adapter variant {variant!r}; choose from {ADAPTER_VARIANTS}.")
    targets = {
        "q8": _LANGUAGE_Q,
        "qkvo16": _LANGUAGE_ATTENTION,
        "shared16": rf"(?:{_LANGUAGE_ATTENTION})|(?:{_LANGUAGE_SHARED})",
    }
    if variant == "audio16":
        target_modules = rf"(?:{_LANGUAGE_ATTENTION})|(?:{_LANGUAGE_SHARED})|(?:{_audio_targets(model_config)})"
    else:
        target_modules = targets[variant]
    rank = 8 if variant == "q8" else 16
    return LoraConfig(
        r=rank,
        lora_alpha=2 * rank,
        target_modules=target_modules,
        lora_dropout=0.0,
        bias="none",
        use_rslora=False,
        revision=REVISION,
    )
