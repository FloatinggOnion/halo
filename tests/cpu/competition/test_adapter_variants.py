"""Regression tests for the Transcribe LoRA target variants."""

import re
from types import SimpleNamespace

import pytest

from tests.common.repo import load_script_module

smoke = load_script_module("competition/transcribe_smoke.py", register=True)
adapters = load_script_module("competition/transcribe_adapters.py", register=True)

ATTENTION_LAYERS = (5, 12, 19, 26, 33, 42)
MOE_LAYERS = (1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51)
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
PREFIX = "base_model.model.model"


def _model_config(layer_count=32):
    return SimpleNamespace(
        audio_config=SimpleNamespace(asr_config=SimpleNamespace(num_hidden_layers=layer_count))
    )


def _language(layer, projection):
    return f"{PREFIX}.language_model.layers.{layer}.mixer.{projection}"


def _matched(variant, paths, layer_count=32):
    config = adapters.lora_config(variant, _model_config(layer_count))
    return {path for path in paths if re.fullmatch(config.target_modules, path)}


LANGUAGE_ATTENTION = {_language(layer, projection) for layer in ATTENTION_LAYERS for projection in PROJECTIONS}
LANGUAGE_Q = {path for path in LANGUAGE_ATTENTION if path.endswith(".q_proj")}
SHARED_EXPERTS = {
    _language(layer, f"shared_experts.{projection}")
    for layer in MOE_LAYERS
    for projection in ("up_proj", "down_proj")
}
ROUTED_EXPERTS = {
    _language(layer, f"experts.{projection}")
    for layer in MOE_LAYERS
    for projection in ("up_proj", "down_proj")
}
ASR_ATTENTION = {
    f"{PREFIX}.audio_tower.asr_encoder.layers.{layer}.self_attn.{projection}"
    for layer in range(32)
    for projection in PROJECTIONS
}
PROJECTOR = f"{PREFIX}.multi_modal_projector"
TIMESTAMPS = {
    f"{PREFIX}.word_timestamp_encoder.layers.{layer}.self_attn.{projection}"
    for layer in range(2)
    for projection in PROJECTIONS
}
MAMBA = {
    _language(0, "in_proj"),
    _language(0, "out_proj"),
    _language(0, "q_proj"),
    _language(41, "q_proj"),
}
ALL_PATHS = LANGUAGE_ATTENTION | SHARED_EXPERTS | ROUTED_EXPERTS | ASR_ATTENTION | TIMESTAMPS | MAMBA | {PROJECTOR}


@pytest.mark.parametrize(
    ("variant", "expected"),
    (
        ("q8", LANGUAGE_Q),
        ("qkvo16", LANGUAGE_ATTENTION),
        ("shared16", LANGUAGE_ATTENTION | SHARED_EXPERTS),
        (
            "audio16",
            LANGUAGE_ATTENTION
            | SHARED_EXPERTS
            | {PROJECTOR}
            | {path for path in ASR_ATTENTION if ".layers.30." in path or ".layers.31." in path},
        ),
    ),
)
def test_regex_matches_exact_variant_modules(variant, expected):
    assert len(LANGUAGE_Q) == 6
    assert len(LANGUAGE_ATTENTION) == 24
    assert len(SHARED_EXPERTS) == 46
    assert _matched(variant, ALL_PATHS) == expected


def test_audio16_resolves_the_last_two_asr_layers_from_the_config():
    asr_paths = {
        f"{PREFIX}.audio_tower.asr_encoder.layers.{layer}.self_attn.{projection}"
        for layer in range(8)
        for projection in PROJECTIONS
    }
    paths = LANGUAGE_ATTENTION | SHARED_EXPERTS | {PROJECTOR} | asr_paths
    expected_audio = {path for path in asr_paths if ".layers.4." in path or ".layers.5." in path}

    expected = LANGUAGE_ATTENTION | SHARED_EXPERTS | {PROJECTOR} | expected_audio
    assert _matched("audio16", paths, layer_count=6) == expected


@pytest.mark.parametrize("variant", adapters.ADAPTER_VARIANTS)
def test_routed_experts_are_never_targeted(variant):
    assert _matched(variant, ROUTED_EXPERTS) == set()


@pytest.mark.parametrize(
    ("variant", "rank"),
    (("q8", 8), ("qkvo16", 16), ("shared16", 16), ("audio16", 16)),
)
def test_rank_alpha_and_lora_settings(variant, rank):
    config = adapters.lora_config(variant, _model_config())

    assert config.r == rank
    assert config.lora_alpha == 2 * rank
    assert config.lora_dropout == 0.0
    assert config.bias == "none"
    assert config.use_rslora is False


def test_q8_preserves_the_legacy_default():
    config = adapters.lora_config("q8")

    assert config.r == 8
    assert config.lora_alpha == 16
    assert config.revision == smoke.REVISION
    assert _matched("q8", ALL_PATHS) == LANGUAGE_Q


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
