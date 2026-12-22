"""Encoder, LLM, reverse generator, and benchmark registry for Language-Native (arXiv:2612.02712)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

__all__ = [
    "BenchmarkSpec",
    "EncoderSpec",
    "GeneratorSpec",
    "LLMSpec",
    "SOTA_BENCHMARKS",
    "SOTA_ENCODERS",
    "SOTA_GENERATORS",
    "SOTA_LLMS",
    "encoder_scale_ladder",
    "encoders_by_modality",
    "get_benchmark",
    "get_encoder",
    "get_generator",
    "get_llm",
    "llm_scale_ladder",
    "llms_fitting_vram",
]

Modality = Literal["image", "video", "audio", "fmri", "timeseries"]
PretrainingParadigm = Literal[
    "pure_ssl",
    "contrastive_vl",
    "caption_generative",
    "agglomerative_distill",
    "world_model_ssl",
    "probabilistic_ts",
]
LoaderKind = Literal["transformers", "timm", "open_clip", "custom_remote_code", "direct_safetensors", "custom_package"]
GatingLevel = Literal["none", "auto", "manual"]
LLMFamily = Literal[
    "qwen3",
    "qwen3_5",
    "qwen4",
    "llama3",
    "smollm3",
    "olmo3",
    "nemotron3",
    "deepseek",
    "inkling",
    "flung",
    "llada",
    "k2",
]
PrecisionKind = Literal["bf16", "fp8"]
AttentionPattern = Literal[
    "full_gqa",
    "dense_nope",
    "dense_swa",
    "hybrid_deltanet_3to1",
    "hybrid_qsa_gdn_hc4",
    "hybrid_mamba2",
    "hybrid_mamba2_moe",
    "hc4_moe",
    "looped_moe",
    "block_flow_dit",
    "bidirectional_mdm",
]
HardwareTier = Literal[
    "gpu_10gb",
    "gpu_48gb",
    "gpu_80gb",
    "gpu_2x80gb",
    "gpu_4x80gb",
]


def _require_pos_int(name: str, val: object, min_val: int = 1) -> None:
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise ValueError(f"{name} must be int >= {min_val}, got {val!r}")


def _require_pos_float(name: str, val: object) -> None:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite float > 0, got {val!r}")


def _require_nonempty_str(name: str, val: object) -> None:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{name} must be a non-empty string, got {val!r}")


@dataclass(frozen=True)
class EncoderSpec:
    """Verified architectural, loader, VRAM, and gating specification for a modality encoder."""

    key: str
    hf_id: str
    ungated_hf_id: str | None
    family: str
    modality: Modality
    pretraining_paradigm: PretrainingParadigm
    scale_ladder: str | None
    scale_rank: int
    params_m: float
    hidden_dim: int
    num_layers: int
    patch_size: int | tuple[int, int] | None
    default_resolution: int | tuple[int, int] | None
    num_patches: int | None
    prefix_tokens: int
    loader: LoaderKind
    trust_remote_code: bool
    standard_env_compat: bool
    local_cache_path: str | None
    weight_gb: float
    vram_bf16_gb: float
    gated: GatingLevel
    license: str
    notes: str = ""

    def __post_init__(self) -> None:
        _require_nonempty_str("key", self.key)
        _require_nonempty_str("hf_id", self.hf_id)
        if self.ungated_hf_id is not None:
            _require_nonempty_str("ungated_hf_id", self.ungated_hf_id)
        _require_nonempty_str("family", self.family)
        if self.modality not in ("image", "video", "audio", "fmri", "timeseries"):
            raise ValueError(f"unsupported modality: {self.modality!r}")
        if self.pretraining_paradigm not in (
            "pure_ssl",
            "contrastive_vl",
            "caption_generative",
            "agglomerative_distill",
            "world_model_ssl",
            "probabilistic_ts",
        ):
            raise ValueError(f"unsupported pretraining_paradigm: {self.pretraining_paradigm!r}")
        _require_pos_int("scale_rank", self.scale_rank, 0)
        _require_pos_float("params_m", self.params_m)
        _require_pos_int("hidden_dim", self.hidden_dim, 1)
        _require_pos_int("num_layers", self.num_layers, 1)
        if self.num_patches is not None:
            _require_pos_int("num_patches", self.num_patches, 1)
        _require_pos_int("prefix_tokens", self.prefix_tokens, 0)
        if self.loader not in (
            "transformers",
            "timm",
            "open_clip",
            "custom_remote_code",
            "direct_safetensors",
            "custom_package",
        ):
            raise ValueError(f"unsupported loader: {self.loader!r}")
        _require_pos_float("weight_gb", self.weight_gb)
        _require_pos_float("vram_bf16_gb", self.vram_bf16_gb)
        if self.gated not in ("none", "auto", "manual"):
            raise ValueError(f"unsupported gated level: {self.gated!r}")
        _require_nonempty_str("license", self.license)
        if self.gated == "none" and self.ungated_hf_id is None:
            raise ValueError(f"{self.key}: ungated model must set ungated_hf_id")

    @property
    def is_gated(self) -> bool:
        return self.gated != "none"

    @property
    def has_ungated_mirror(self) -> bool:
        return self.ungated_hf_id is not None

    def resolve_hf_id(self, *, prefer_ungated: bool = True) -> str:
        if not prefer_ungated:
            return self.hf_id
        if self.ungated_hf_id is not None:
            return self.ungated_hf_id
        raise ValueError(f"encoder {self.key!r} ({self.hf_id}) is gated ({self.gated}) with no ungated mirror")


@dataclass(frozen=True)
class LLMSpec:
    """Verified architectural, precision, VRAM, and splicing spec for a frozen target LLM."""

    key: str
    hf_id: str
    ungated_hf_id: str | None
    family: LLMFamily
    scale_ladder: str
    params_b: float
    active_params_b: float
    hidden_dim: int
    num_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    model_type: str
    architecture_class: str
    precision: PrecisionKind
    attention_pattern: AttentionPattern
    ced_b1_mid_compatible: bool
    nested_text_config: bool
    min_transformers_version: str
    standard_env_compat: bool
    local_cache_path: str | None
    weight_gb: float
    vram_bf16_gb: float
    vram_fp8_gb: float
    recommended_hardware: HardwareTier
    gated: GatingLevel
    license: str
    notes: str = ""

    def __post_init__(self) -> None:
        _require_nonempty_str("key", self.key)
        _require_nonempty_str("hf_id", self.hf_id)
        if self.ungated_hf_id is not None:
            _require_nonempty_str("ungated_hf_id", self.ungated_hf_id)
        _require_nonempty_str("scale_ladder", self.scale_ladder)
        _require_pos_float("params_b", self.params_b)
        _require_pos_float("active_params_b", self.active_params_b)
        if self.active_params_b > self.params_b + 1e-6:
            raise ValueError(f"{self.key}: active_params_b ({self.active_params_b}) > params_b ({self.params_b})")
        _require_pos_int("hidden_dim", self.hidden_dim, 1)
        _require_pos_int("num_layers", self.num_layers, 2)
        _require_pos_int("num_attention_heads", self.num_attention_heads, 1)
        _require_pos_int("num_key_value_heads", self.num_key_value_heads, 1)
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"{self.key}: num_key_value_heads ({self.num_key_value_heads}) must divide "
                f"num_attention_heads ({self.num_attention_heads})"
            )
        _require_pos_int("head_dim", self.head_dim, 1)
        _require_nonempty_str("model_type", self.model_type)
        _require_nonempty_str("architecture_class", self.architecture_class)
        if self.precision not in ("bf16", "fp8"):
            raise ValueError(f"unsupported precision: {self.precision!r}")
        _require_nonempty_str("min_transformers_version", self.min_transformers_version)
        _require_pos_float("weight_gb", self.weight_gb)
        _require_pos_float("vram_bf16_gb", self.vram_bf16_gb)
        _require_pos_float("vram_fp8_gb", self.vram_fp8_gb)
        if self.vram_fp8_gb >= self.vram_bf16_gb:
            raise ValueError(f"{self.key}: vram_fp8_gb ({self.vram_fp8_gb}) must be < vram_bf16_gb ({self.vram_bf16_gb})")
        if self.gated not in ("none", "auto", "manual"):
            raise ValueError(f"unsupported gated level: {self.gated!r}")
        _require_nonempty_str("license", self.license)
        if self.gated == "none" and self.ungated_hf_id is None:
            raise ValueError(f"{self.key}: ungated LLM must set ungated_hf_id")

    @property
    def is_gated(self) -> bool:
        return self.gated != "none"

    @property
    def is_moe(self) -> bool:
        return self.active_params_b < self.params_b

    def vram_gb(self, precision: PrecisionKind | None = None) -> float:
        mode = self.precision if precision is None else precision
        if mode == "bf16":
            return self.vram_bf16_gb
        if mode == "fp8":
            return self.vram_fp8_gb
        raise ValueError(f"unsupported precision: {mode!r}")

    def resolve_hf_id(self, *, prefer_ungated: bool = True) -> str:
        if not prefer_ungated:
            return self.hf_id
        if self.ungated_hf_id is not None:
            return self.ungated_hf_id
        raise ValueError(f"LLM {self.key!r} ({self.hf_id}) is gated ({self.gated}) with no ungated mirror")


@dataclass(frozen=True)
class GeneratorSpec:
    """Verified 1024px frozen reverse image generator specification."""

    key: str
    hf_id: str
    text_encoder_family: str
    conditioning_layers: tuple[int, ...]
    default_route_sensory: Literal["r1_direct", "r2_splice"]
    default_route_text: Literal["r1_direct", "r2_splice"]
    resolution: int
    default_steps: int
    license: str
    notes: str = ""


@dataclass(frozen=True)
class BenchmarkSpec:
    """Public benchmark specification used in arXiv:2612.02712."""

    key: str
    hf_id: str
    modality: Modality
    task: str
    num_rows: int | None
    gated: GatingLevel
    license: str
    notes: str = ""


SOTA_ENCODERS: dict[str, EncoderSpec] = {
    # --- Vision Encoders (Core Aligned + Same-Scale ViT-L Pareto Frontier) ---
    "dinov3_vitb16": EncoderSpec(
        key="dinov3_vitb16",
        hf_id="facebook/dinov3-vitb16-pretrain-lvd1689m",
        ungated_hf_id="timm/vit_base_patch16_dinov3.lvd1689m",
        family="dinov3",
        modality="image",
        pretraining_paradigm="pure_ssl",
        scale_ladder="dinov3_ssl",
        scale_rank=0,
        params_m=85.66,
        hidden_dim=768,
        num_layers=12,
        patch_size=16,
        default_resolution=224,
        num_patches=196,
        prefix_tokens=5,
        loader="timm",
        trust_remote_code=False,
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=0.319,
        vram_bf16_gb=0.50,
        gated="manual",
        license="dinov3-license",
        notes="1 CLS + 4 registers; used in controlled objective ablation pilots.",
    ),
    "dinov3_vitl16": EncoderSpec(
        key="dinov3_vitl16",
        hf_id="facebook/dinov3-vitl16-pretrain-lvd1689m",
        ungated_hf_id="LibreYOLO/LibreDINOv3vitl16",
        family="dinov3",
        modality="image",
        pretraining_paradigm="pure_ssl",
        scale_ladder="dinov3_ssl",
        scale_rank=1,
        params_m=303.13,
        hidden_dim=1024,
        num_layers=24,
        patch_size=16,
        default_resolution=224,
        num_patches=196,
        prefix_tokens=5,
        loader="transformers",
        trust_remote_code=False,
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=1.129,
        vram_bf16_gb=1.10,
        gated="manual",
        license="dinov3-license",
        notes="Primary pure-SSL ViT-L/16 vision encoder (1 CLS + 4 registers).",
    ),
    "openvision2_vitl14_224": EncoderSpec(
        key="openvision2_vitl14_224",
        hf_id="UCSC-VLAA/openvision2-vit-large-patch14-224-vision-only",
        ungated_hf_id="UCSC-VLAA/openvision2-vit-large-patch14-224-vision-only",
        family="openvision2",
        modality="image",
        pretraining_paradigm="caption_generative",
        scale_ladder=None,
        scale_rank=0,
        params_m=304.00,
        hidden_dim=1024,
        num_layers=24,
        patch_size=14,
        default_resolution=224,
        num_patches=256,
        prefix_tokens=1,
        loader="open_clip",
        trust_remote_code=False,
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=0.818,
        vram_bf16_gb=1.10,
        gated="none",
        license="apache-2.0",
        notes="Primary caption-generative ViT-L/14 vision encoder.",
    ),
    "c_radiov3_l": EncoderSpec(
        key="c_radiov3_l",
        hf_id="nvidia/C-RADIOv3-L",
        ungated_hf_id="nvidia/C-RADIOv3-L",
        family="c_radiov3",
        modality="image",
        pretraining_paradigm="agglomerative_distill",
        scale_ladder="vitl_pareto",
        scale_rank=0,
        params_m=320.00,
        hidden_dim=1024,
        num_layers=24,
        patch_size=16,
        default_resolution=512,
        num_patches=1024,
        prefix_tokens=0,
        loader="direct_safetensors",
        trust_remote_code=True,
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=1.200,
        vram_bf16_gb=1.40,
        gated="none",
        license="nvidia-open-model-license",
        notes="Same-scale ViT-L Pareto comparator; use load_cradio_direct_safetensors under transformers 5.x.",
    ),
    "pe_spatial_l14_448": EncoderSpec(
        key="pe_spatial_l14_448",
        hf_id="facebook/PE-Spatial-L14-448",
        ungated_hf_id="timm/vit_pe_spatial_large_patch14_448.fb",
        family="pe_spatial",
        modality="image",
        pretraining_paradigm="contrastive_vl",
        scale_ladder="vitl_pareto",
        scale_rank=1,
        params_m=303.96,
        hidden_dim=1024,
        num_layers=24,
        patch_size=14,
        default_resolution=448,
        num_patches=1024,
        prefix_tokens=1,
        loader="timm",
        trust_remote_code=False,
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=1.132,
        vram_bf16_gb=1.50,
        gated="none",
        license="apache-2.0",
        notes="Same-scale ViT-L Pareto comparator (spatial-aligned Perception Encoder).",
    ),
    "tipsv2_vitl14": EncoderSpec(
        key="tipsv2_vitl14",
        hf_id="google/tipsv2-l14",
        ungated_hf_id="timm/vit_large_patch14_reg1_tipsv2.webli",
        family="tipsv2",
        modality="image",
        pretraining_paradigm="contrastive_vl",
        scale_ladder="vitl_pareto",
        scale_rank=2,
        params_m=304.01,
        hidden_dim=1024,
        num_layers=24,
        patch_size=14,
        default_resolution=448,
        num_patches=1024,
        prefix_tokens=2,
        loader="timm",
        trust_remote_code=False,
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=1.133,
        vram_bf16_gb=1.30,
        gated="none",
        license="apache-2.0",
        notes="Same-scale ViT-L Pareto comparator (1 CLS + 1 register; expects [0, 1] pixel inputs).",
    ),
    "siglip2_vitl16_512": EncoderSpec(
        key="siglip2_vitl16_512",
        hf_id="google/siglip2-large-patch16-512",
        ungated_hf_id="google/siglip2-large-patch16-512",
        family="siglip2",
        modality="image",
        pretraining_paradigm="contrastive_vl",
        scale_ladder="vitl_pareto",
        scale_rank=3,
        params_m=303.20,
        hidden_dim=1024,
        num_layers=24,
        patch_size=16,
        default_resolution=512,
        num_patches=1024,
        prefix_tokens=0,
        loader="transformers",
        trust_remote_code=False,
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=1.130,
        vram_bf16_gb=1.30,
        gated="none",
        license="apache-2.0",
        notes="Same-scale ViT-L Pareto comparator (SigLIP-2-L/16 at 512px).",
    ),
    # --- Audio, Video, 7T fMRI, and 5th-Modality Time Series ---
    "dasheng_0_6b": EncoderSpec(
        key="dasheng_0_6b",
        hf_id="mispeech/dasheng-0.6B",
        ungated_hf_id="mispeech/dasheng-0.6B",
        family="dasheng",
        modality="audio",
        pretraining_paradigm="pure_ssl",
        scale_ladder=None,
        scale_rank=0,
        params_m=630.33,
        hidden_dim=1280,
        num_layers=32,
        patch_size=(64, 4),
        default_resolution=(64, 1008),
        num_patches=252,
        prefix_tokens=0,
        loader="custom_remote_code",
        trust_remote_code=True,
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=2.348,
        vram_bf16_gb=1.80,
        gated="none",
        license="apache-2.0",
        notes="Primary pure-SSL general audio encoder (AudioCaps, Clotho, VALOR-32K).",
    ),
    "vjepa2_1_vitl_384": EncoderSpec(
        key="vjepa2_1_vitl_384",
        hf_id="apiantonio/vjepa2.1-vit-large-384",
        ungated_hf_id="apiantonio/vjepa2.1-vit-large-384",
        family="vjepa2_1",
        modality="video",
        pretraining_paradigm="world_model_ssl",
        scale_ladder=None,
        scale_rank=0,
        params_m=327.65,
        hidden_dim=1024,
        num_layers=24,
        patch_size=16,
        default_resolution=384,
        num_patches=18432,
        prefix_tokens=0,
        loader="custom_remote_code",
        trust_remote_code=True,
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=1.221,
        vram_bf16_gb=3.20,
        gated="none",
        license="mit",
        notes="Primary video world-model SSL encoder (MSR-VTT, VALOR-32K, and VLM SFT LN L0).",
    ),
    "brain_jepa": EncoderSpec(
        key="brain_jepa",
        hf_id="local/brain-jepa-vit6",
        ungated_hf_id="local/brain-jepa-vit6",
        family="brain_jepa",
        modality="fmri",
        pretraining_paradigm="world_model_ssl",
        scale_ladder="fmri_cortical",
        scale_rank=0,
        params_m=42.50,
        hidden_dim=768,
        num_layers=6,
        patch_size=None,
        default_resolution=None,
        num_patches=450,
        prefix_tokens=0,
        loader="custom_package",
        trust_remote_code=False,
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=0.170,
        vram_bf16_gb=0.35,
        gated="none",
        license="mit",
        notes="6-layer 768D 8-head 3D-RoPE sparse cortical ViT trained from scratch per NSD subject (S01, S02, S05, S07; top-4 blocks + final LN = 28.35M params).",
    ),
    "brain_mae": EncoderSpec(
        key="brain_mae",
        hf_id="local/brain-mae-vit6",
        ungated_hf_id="local/brain-mae-vit6",
        family="brain_mae",
        modality="fmri",
        pretraining_paradigm="pure_ssl",
        scale_ladder="fmri_cortical",
        scale_rank=1,
        params_m=42.50,
        hidden_dim=768,
        num_layers=6,
        patch_size=None,
        default_resolution=None,
        num_patches=450,
        prefix_tokens=0,
        loader="custom_package",
        trust_remote_code=False,
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=0.170,
        vram_bf16_gb=0.35,
        gated="none",
        license="mit",
        notes="6-layer 768D 8-head 3D-RoPE sparse cortical MAE ViT trained from scratch per NSD subject (S01, S02, S05, S07; top-4 blocks + final LN = 28.35M params).",
    ),
    "chronos3_base": EncoderSpec(
        key="chronos3_base",
        hf_id="amazon/chronos-3-base",
        ungated_hf_id="amazon/chronos-3-base",
        family="chronos3",
        modality="timeseries",
        pretraining_paradigm="probabilistic_ts",
        scale_ladder=None,
        scale_rank=0,
        params_m=200.00,
        hidden_dim=1024,
        num_layers=24,
        patch_size=16,
        default_resolution=1024,
        num_patches=64,
        prefix_tokens=0,
        loader="custom_package",
        trust_remote_code=False,
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=0.800,
        vram_bf16_gb=1.00,
        gated="none",
        license="apache-2.0",
        notes="5th-modality continuous time-series foundation encoder (24L d=1024, 103-quantile head; strict text=None).",
    ),
}


SOTA_LLMS: dict[str, LLMSpec] = {
    # --- Reference Hubs ---
    "qwen3_14b": LLMSpec(
        key="qwen3_14b",
        hf_id="Qwen/Qwen3-14B",
        ungated_hf_id="Qwen/Qwen3-14B",
        family="qwen3",
        scale_ladder="qwen3_dense",
        params_b=14.77,
        active_params_b=14.77,
        hidden_dim=5120,
        num_layers=40,
        num_attention_heads=40,
        num_key_value_heads=8,
        head_dim=128,
        model_type="qwen3",
        architecture_class="Qwen3ForCausalLM",
        precision="bf16",
        attention_pattern="full_gqa",
        ced_b1_mid_compatible=True,
        nested_text_config=False,
        min_transformers_version="4.51.0",
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=27.508,
        vram_bf16_gb=31.5,
        vram_fp8_gb=16.5,
        recommended_hardware="gpu_48gb",
        gated="none",
        license="apache-2.0",
        notes="Primary reference language model (Layer 13, 32.5% depth, d_ref=5120).",
    ),
    "llama3_2_3b_instruct": LLMSpec(
        key="llama3_2_3b_instruct",
        hf_id="meta-llama/Llama-3.2-3B-Instruct",
        ungated_hf_id="unsloth/Llama-3.2-3B-Instruct",
        family="llama3",
        scale_ladder="llama3_dense",
        params_b=3.21,
        active_params_b=3.21,
        hidden_dim=3072,
        num_layers=28,
        num_attention_heads=24,
        num_key_value_heads=8,
        head_dim=128,
        model_type="llama",
        architecture_class="LlamaForCausalLM",
        precision="bf16",
        attention_pattern="full_gqa",
        ced_b1_mid_compatible=True,
        nested_text_config=False,
        min_transformers_version="4.45.0",
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=5.984,
        vram_bf16_gb=7.5,
        vram_fp8_gb=4.2,
        recommended_hardware="gpu_10gb",
        gated="manual",
        license="llama3.2",
        notes="Second reference language model (Layer 9, 32.1% depth, d_ref=3072).",
    ),
    # --- Core 6-LLM Evaluation Panel ---
    "smollm3_3b": LLMSpec(
        key="smollm3_3b",
        hf_id="HuggingFaceTB/SmolLM3-3B",
        ungated_hf_id="HuggingFaceTB/SmolLM3-3B",
        family="smollm3",
        scale_ladder="core_6llm",
        params_b=3.08,
        active_params_b=3.08,
        hidden_dim=2048,
        num_layers=36,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=128,
        model_type="smollm3",
        architecture_class="SmolLM3ForCausalLM",
        precision="bf16",
        attention_pattern="dense_nope",
        ced_b1_mid_compatible=True,
        nested_text_config=False,
        min_transformers_version="4.53.0",
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=6.10,
        vram_bf16_gb=7.5,
        vram_fp8_gb=4.2,
        recommended_hardware="gpu_10gb",
        gated="none",
        license="apache-2.0",
        notes="Core 6-LLM panel target (Layer 12, NoPE/RoPE hybrid).",
    ),
    "nemotron3_4b": LLMSpec(
        key="nemotron3_4b",
        hf_id="nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
        ungated_hf_id="nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
        family="nemotron3",
        scale_ladder="nemotron3_mamba",
        params_b=4.00,
        active_params_b=4.00,
        hidden_dim=3136,
        num_layers=42,
        num_attention_heads=40,
        num_key_value_heads=8,
        head_dim=128,
        model_type="nemotron_h",
        architecture_class="NemotronHForCausalLM",
        precision="bf16",
        attention_pattern="hybrid_mamba2",
        ced_b1_mid_compatible=True,
        nested_text_config=False,
        min_transformers_version="5.0.0",
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=8.00,
        vram_bf16_gb=10.0,
        vram_fp8_gb=5.5,
        recommended_hardware="gpu_48gb",
        gated="none",
        license="nvidia-open-model-license",
        notes="Dense Mamba-2 hybrid target in core 6-LLM panel (Layer 16).",
    ),
    "olmo3_7b": LLMSpec(
        key="olmo3_7b",
        hf_id="allenai/Olmo-3-7B-Instruct",
        ungated_hf_id="allenai/Olmo-3-7B-Instruct",
        family="olmo3",
        scale_ladder="core_6llm",
        params_b=7.30,
        active_params_b=7.30,
        hidden_dim=4096,
        num_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        model_type="olmo3",
        architecture_class="Olmo3ForCausalLM",
        precision="bf16",
        attention_pattern="dense_swa",
        ced_b1_mid_compatible=True,
        nested_text_config=False,
        min_transformers_version="4.57.0",
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=14.60,
        vram_bf16_gb=17.0,
        vram_fp8_gb=9.5,
        recommended_hardware="gpu_48gb",
        gated="none",
        license="apache-2.0",
        notes="Core 6-LLM panel target (Layer 11, interleaved SWA + full attention).",
    ),
    "qwen3_8b": LLMSpec(
        key="qwen3_8b",
        hf_id="Qwen/Qwen3-8B",
        ungated_hf_id="Qwen/Qwen3-8B",
        family="qwen3",
        scale_ladder="qwen3_dense",
        params_b=8.19,
        active_params_b=8.19,
        hidden_dim=4096,
        num_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        model_type="qwen3",
        architecture_class="Qwen3ForCausalLM",
        precision="bf16",
        attention_pattern="full_gqa",
        ced_b1_mid_compatible=True,
        nested_text_config=False,
        min_transformers_version="4.51.0",
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=15.256,
        vram_bf16_gb=18.0,
        vram_fp8_gb=9.5,
        recommended_hardware="gpu_48gb",
        gated="none",
        license="apache-2.0",
        notes="Core 6-LLM panel target (Layer 12).",
    ),
    "qwen3_5_27b": LLMSpec(
        key="qwen3_5_27b",
        hf_id="Qwen/Qwen3.5-27B",
        ungated_hf_id="Qwen/Qwen3.5-27B",
        family="qwen3_5",
        scale_ladder="qwen3_5_hybrid",
        params_b=27.78,
        active_params_b=27.78,
        hidden_dim=5120,
        num_layers=64,
        num_attention_heads=24,
        num_key_value_heads=4,
        head_dim=256,
        model_type="qwen3_5",
        architecture_class="Qwen3_5ForConditionalGeneration",
        precision="bf16",
        attention_pattern="hybrid_deltanet_3to1",
        ced_b1_mid_compatible=True,
        nested_text_config=True,
        min_transformers_version="5.20.0",
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=51.747,
        vram_bf16_gb=58.0,
        vram_fp8_gb=31.0,
        recommended_hardware="gpu_80gb",
        gated="none",
        license="apache-2.0",
        notes="Core 6-LLM panel + generic pure-text bridge target (Layer 21, 3:1 GDN/FullAttn).",
    ),
    # --- Frontier 30B-284B + Hybrid Qwen4 + Non-AR + VLM SFT Target ---
    "qwen3_32b": LLMSpec(
        key="qwen3_32b",
        hf_id="Qwen/Qwen3-32B",
        ungated_hf_id="Qwen/Qwen3-32B",
        family="qwen3",
        scale_ladder="qwen3_dense",
        params_b=32.76,
        active_params_b=32.76,
        hidden_dim=5120,
        num_layers=64,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        model_type="qwen3",
        architecture_class="Qwen3ForCausalLM",
        precision="bf16",
        attention_pattern="full_gqa",
        ced_b1_mid_compatible=True,
        nested_text_config=False,
        min_transformers_version="4.51.0",
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=61.024,
        vram_bf16_gb=68.0,
        vram_fp8_gb=36.5,
        recommended_hardware="gpu_80gb",
        gated="none",
        license="apache-2.0",
        notes="Frontier dense target (Layer 21).",
    ),
    "nemotron3_30b_a3b": LLMSpec(
        key="nemotron3_30b_a3b",
        hf_id="nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
        ungated_hf_id="nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
        family="nemotron3",
        scale_ladder="nemotron3_mamba",
        params_b=30.00,
        active_params_b=3.50,
        hidden_dim=2688,
        num_layers=52,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=128,
        model_type="nemotron_h",
        architecture_class="NemotronHForCausalLM",
        precision="bf16",
        attention_pattern="hybrid_mamba2_moe",
        ced_b1_mid_compatible=True,
        nested_text_config=False,
        min_transformers_version="5.0.0",
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=60.00,
        vram_bf16_gb=66.0,
        vram_fp8_gb=35.0,
        recommended_hardware="gpu_80gb",
        gated="none",
        license="nvidia-open-model-license",
        notes="Frontier Mamba-2 + MoE hybrid target (Layer 17).",
    ),
    "llama3_3_70b_instruct_fp8": LLMSpec(
        key="llama3_3_70b_instruct_fp8",
        hf_id="RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic",
        ungated_hf_id="RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic",
        family="llama3",
        scale_ladder="llama3_dense",
        params_b=70.56,
        active_params_b=70.56,
        hidden_dim=8192,
        num_layers=80,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        model_type="llama",
        architecture_class="LlamaForCausalLM",
        precision="fp8",
        attention_pattern="full_gqa",
        ced_b1_mid_compatible=True,
        nested_text_config=False,
        min_transformers_version="4.48.0",
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=67.679,
        vram_bf16_gb=145.0,
        vram_fp8_gb=76.0,
        recommended_hardware="gpu_80gb",
        gated="none",
        license="llama3.3",
        notes="Frontier 70B FP8 target (Layer 26; K=64 primary).",
    ),
    "qwen4_35b_a3b": LLMSpec(
        key="qwen4_35b_a3b",
        hf_id="Qwen/Qwen4-35B-A3B",
        ungated_hf_id="Qwen/Qwen4-35B-A3B",
        family="qwen4",
        scale_ladder="qwen4_hybrid",
        params_b=35.00,
        active_params_b=3.00,
        hidden_dim=2048,
        num_layers=40,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=128,
        model_type="qwen4",
        architecture_class="Qwen4ForConditionalGeneration",
        precision="bf16",
        attention_pattern="hybrid_qsa_gdn_hc4",
        ced_b1_mid_compatible=True,
        nested_text_config=True,
        min_transformers_version="5.20.0",
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=70.00,
        vram_bf16_gb=78.0,
        vram_fp8_gb=42.0,
        recommended_hardware="gpu_2x80gb",
        gated="none",
        license="apache-2.0",
        notes="40L 3:1 GDN/QSA + 4-stream GatedResidual MoE; L6 GDN / L7 QSA vdelim + L15 zero-pair audio plugin.",
    ),
    "deepseek_v4_flash_0731": LLMSpec(
        key="deepseek_v4_flash_0731",
        hf_id="deepseek-ai/DeepSeek-V4-Flash-0731",
        ungated_hf_id="deepseek-ai/DeepSeek-V4-Flash-0731",
        family="deepseek",
        scale_ladder="frontier_284b",
        params_b=284.00,
        active_params_b=16.00,
        hidden_dim=4096,
        num_layers=43,
        num_attention_heads=64,
        num_key_value_heads=1,
        head_dim=512,
        model_type="deepseek_v4",
        architecture_class="DeepseekV4ForCausalLM",
        precision="fp8",
        attention_pattern="hc4_moe",
        ced_b1_mid_compatible=True,
        nested_text_config=False,
        min_transformers_version="5.0.0",
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=285.00,
        vram_bf16_gb=568.0,
        vram_fp8_gb=305.0,
        recommended_hardware="gpu_4x80gb",
        gated="none",
        license="mit",
        notes="284B 4-stream Hyper-Connections FP8 MoE frontier target (43L, Layer 14).",
    ),
    "inkling_2_mini": LLMSpec(
        key="inkling_2_mini",
        hf_id="thinkingmachines/Inkling-2-Mini",
        ungated_hf_id="thinkingmachines/Inkling-2-Mini",
        family="inkling",
        scale_ladder="looped_moe",
        params_b=26.40,
        active_params_b=5.40,
        hidden_dim=2304,
        num_layers=24,
        num_attention_heads=24,
        num_key_value_heads=8,
        head_dim=128,
        model_type="inkling2_loop",
        architecture_class="Inkling2LoopForConditionalGeneration",
        precision="bf16",
        attention_pattern="looped_moe",
        ced_b1_mid_compatible=True,
        nested_text_config=True,
        min_transformers_version="5.0.0",
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=52.80,
        vram_bf16_gb=58.0,
        vram_fp8_gb=31.0,
        recommended_hardware="gpu_80gb",
        gated="none",
        license="apache-2.0",
        notes="Dual-stream 3-pass looped MoE target (L5 prelude + L0 embed, K=64; Appendix D).",
    ),
    "flung_8b": LLMSpec(
        key="flung_8b",
        hf_id="flung-lm/FLUNG-8B",
        ungated_hf_id="flung-lm/FLUNG-8B",
        family="flung",
        scale_ladder="non_ar",
        params_b=8.00,
        active_params_b=8.00,
        hidden_dim=4096,
        num_layers=34,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        model_type="flung",
        architecture_class="FlungTextDiTModel",
        precision="bf16",
        attention_pattern="block_flow_dit",
        ced_b1_mid_compatible=True,
        nested_text_config=False,
        min_transformers_version="5.0.0",
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=16.00,
        vram_bf16_gb=18.5,
        vram_fp8_gb=10.0,
        recommended_hardware="gpu_48gb",
        gated="none",
        license="apache-2.0",
        notes="Non-autoregressive continuous-flow TextDiT target (34L, Layer 14 mid-depth splice).",
    ),
    "llada_8b": LLMSpec(
        key="llada_8b",
        hf_id="GSAI-ML/LLaDA-8B-Instruct",
        ungated_hf_id="GSAI-ML/LLaDA-8B-Instruct",
        family="llada",
        scale_ladder="non_ar",
        params_b=8.02,
        active_params_b=8.02,
        hidden_dim=4096,
        num_layers=32,
        num_attention_heads=32,
        num_key_value_heads=32,
        head_dim=128,
        model_type="llada",
        architecture_class="LLaDAModelLM",
        precision="bf16",
        attention_pattern="bidirectional_mdm",
        ced_b1_mid_compatible=True,
        nested_text_config=False,
        min_transformers_version="4.51.0",
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=16.04,
        vram_bf16_gb=18.5,
        vram_fp8_gb=10.0,
        recommended_hardware="gpu_48gb",
        gated="none",
        license="mit",
        notes="Non-autoregressive bidirectional masked-diffusion LM target (Layer 6 splice).",
    ),
    "k2_horizon_3_7b": LLMSpec(
        key="k2_horizon_3_7b",
        hf_id="IFM/K2-Horizon-3.7B",
        ungated_hf_id="IFM/K2-Horizon-3.7B",
        family="k2",
        scale_ladder="vlm_sft",
        params_b=3.70,
        active_params_b=3.70,
        hidden_dim=2560,
        num_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        model_type="k2_horizon",
        architecture_class="K2HorizonForCausalLM",
        precision="bf16",
        attention_pattern="full_gqa",
        ced_b1_mid_compatible=True,
        nested_text_config=False,
        min_transformers_version="5.0.0",
        standard_env_compat=True,
        local_cache_path=None,
        weight_gb=7.40,
        vram_bf16_gb=9.5,
        vram_fp8_gb=5.2,
        recommended_hardware="gpu_48gb",
        gated="none",
        license="apache-2.0",
        notes="Downstream VLM SFT backbone for LN L0 unrotated [H_s, H_p] Q^T vs LLaVA/LiT connector curves (0M-200M).",
    ),
}


SOTA_GENERATORS: dict[str, GeneratorSpec] = {
    "z_image_turbo": GeneratorSpec(
        key="z_image_turbo",
        hf_id="Tongyi-MAI/Z-Image-Turbo",
        text_encoder_family="qwen3_4b",
        conditioning_layers=(35,),
        default_route_sensory="r1_direct",
        default_route_text="r1_direct",
        resolution=1024,
        default_steps=9,
        license="apache-2.0",
        notes="1024px frozen diffusion generator steered via Route 1 direct L35 conditioning or Route 2 L12 Qwen3-4B splicing.",
    ),
    "flux3_image_klein": GeneratorSpec(
        key="flux3_image_klein",
        hf_id="black-forest-labs/flux-3-image-klein",
        text_encoder_family="qwen3_vl_4b",
        conditioning_layers=(4, 8, 12, 16, 20, 24, 28, 32),
        default_route_sensory="r1_direct",
        default_route_text="r2_splice",
        resolution=1024,
        default_steps=16,
        license="flux-non-commercial",
        notes="1024px 16-step flow-map DiT (prompt_upsampler disabled); R1-8L for sensory, R2-L4/L12 for text LLMs.",
    ),
}


SOTA_BENCHMARKS: dict[str, BenchmarkSpec] = {
    "coco": BenchmarkSpec(
        key="coco",
        hf_id="HuggingFaceM4/COCO",
        modality="image",
        task="image_captioning_and_rae_rfid",
        num_rows=5000,
        gated="none",
        license="cc-by-4.0",
        notes="COCO-2017 captioning (N=300 non-sel split) and RAE-rFID (5k val, 256px).",
    ),
    "flickr30k": BenchmarkSpec(
        key="flickr30k",
        hf_id="nlphuji/flickr30k",
        modality="image",
        task="ood_image_captioning",
        num_rows=1000,
        gated="none",
        license="custom-research",
        notes="OOD image captioning and CIDEr-D benchmark.",
    ),
    "spair71k": BenchmarkSpec(
        key="spair71k",
        hf_id="probebench/spair71k",
        modality="image",
        task="semantic_keypoint_correspondence",
        num_rows=12234,
        gated="none",
        license="mit",
        notes="ProbeBench correspondence PCK@0.10.",
    ),
    "ade20k": BenchmarkSpec(
        key="ade20k",
        hf_id="scene_parse_150",
        modality="image",
        task="dense_semantic_segmentation",
        num_rows=2000,
        gated="none",
        license="bsd-3-clause",
        notes="ProbeBench linear-probe dense segmentation mIoU.",
    ),
    "nyuv2": BenchmarkSpec(
        key="nyuv2",
        hf_id="probebench/nyuv2",
        modality="image",
        task="monocular_depth_and_surface_normals",
        num_rows=654,
        gated="none",
        license="mit",
        notes="ProbeBench NYUv2 depth RMSE/delta1 and surface normals mean angular error.",
    ),
    "audiocaps": BenchmarkSpec(
        key="audiocaps",
        hf_id="OpenSound/AudioCaps",
        modality="audio",
        task="audio_captioning",
        num_rows=51812,
        gated="none",
        license="cc-by-nc-4.0",
        notes="Audio captioning and reverse audio-to-image synthesis.",
    ),
    "clotho": BenchmarkSpec(
        key="clotho",
        hf_id="clotho/clotho-v2",
        modality="audio",
        task="audio_captioning",
        num_rows=1045,
        gated="none",
        license="custom-research",
        notes="Primary 6-LLM audio zero-pair transfer benchmark.",
    ),
    "msr_vtt": BenchmarkSpec(
        key="msr_vtt",
        hf_id="friedrichor/MSR-VTT",
        modality="video",
        task="video_captioning",
        num_rows=17010,
        gated="none",
        license="unknown",
        notes="Primary 6-LLM video zero-pair transfer benchmark.",
    ),
    "valor_32k": BenchmarkSpec(
        key="valor_32k",
        hf_id="valor/VALOR-32K",
        modality="video",
        task="audio_visual_qa_and_captioning",
        num_rows=32000,
        gated="none",
        license="custom-research",
        notes="Zero-pair audio-plugin omni AVQA and joint audio-video captioning.",
    ),
    "valor_avqa": BenchmarkSpec(
        key="valor_avqa",
        hf_id="valor/VALOR-32K",
        modality="video",
        task="audio_visual_multiple_choice_qa",
        num_rows=500,
        gated="none",
        license="custom-research",
        notes="Zero-pair audio-plugin VALOR-AVQA benchmark (audio-dependent vs visual-only split).",
    ),
    "nocaps": BenchmarkSpec(
        key="nocaps",
        hf_id="HuggingFaceM4/NoCaps",
        modality="image",
        task="ood_novel_object_captioning",
        num_rows=4500,
        gated="none",
        license="cc-by-4.0",
        notes="OOD novel-object image captioning evaluation.",
    ),
    "navi_3d": BenchmarkSpec(
        key="navi_3d",
        hf_id="probebench/navi",
        modality="image",
        task="3d_multi_view_correspondence",
        num_rows=3200,
        gated="none",
        license="apache-2.0",
        notes="ProbeBench 3D multi-view keypoint correspondence benchmark.",
    ),
    "imagenet_1k": BenchmarkSpec(
        key="imagenet_1k",
        hf_id="ILSVRC/imagenet-1k",
        modality="image",
        task="linear_classification_and_rae_rfid",
        num_rows=50000,
        gated="manual",
        license="custom-research",
        notes="ImageNet-1K 1000-way linear probe and RAE-rFID reconstruction benchmark.",
    ),
    "pope": BenchmarkSpec(
        key="pope",
        hf_id="lmms-lab/POPE",
        modality="image",
        task="object_hallucination_yes_no",
        num_rows=9000,
        gated="none",
        license="mit",
        notes="POPE visual grounding and anti-hallucination yes/no evaluation (VLM SFT).",
    ),
    "mmstar": BenchmarkSpec(
        key="mmstar",
        hf_id="Lin-Chen/MMStar",
        modality="image",
        task="multimodal_visual_reasoning_mcqa",
        num_rows=1500,
        gated="none",
        license="apache-2.0",
        notes="MMStar vision-indispensable multimodal MCQA evaluation (VLM SFT).",
    ),
    "mvbench": BenchmarkSpec(
        key="mvbench",
        hf_id="OpenGVLab/MVBench",
        modality="video",
        task="temporal_video_understanding_mcqa",
        num_rows=4000,
        gated="none",
        license="mit",
        notes="MVBench multi-task temporal video understanding benchmark (VLM SFT).",
    ),
    "perception_test": BenchmarkSpec(
        key="perception_test",
        hf_id="lmms-lab/PerceptionTest_Val",
        modality="video",
        task="video_perception_mcqa",
        num_rows=5000,
        gated="none",
        license="apache-2.0",
        notes="PerceptionTest validation video perception benchmark (VLM SFT).",
    ),
    "tempcompass": BenchmarkSpec(
        key="tempcompass",
        hf_id="lmms-lab/TempCompass",
        modality="video",
        task="temporal_sensitivity_video_mcqa",
        num_rows=1500,
        gated="none",
        license="apache-2.0",
        notes="TempCompass temporal sensitivity video benchmark (VLM SFT).",
    ),
    "video_mme": BenchmarkSpec(
        key="video_mme",
        hf_id="lmms-lab/Video-MME",
        modality="video",
        task="long_form_video_mcqa",
        num_rows=2700,
        gated="none",
        license="apache-2.0",
        notes="Video-MME comprehensive video understanding benchmark (VLM SFT).",
    ),
    "nsd_fmri": BenchmarkSpec(
        key="nsd_fmri",
        hf_id="natural-scenes-dataset/NSD",
        modality="fmri",
        task="7t_human_fmri_mind_reading",
        num_rows=982,
        gated="none",
        license="custom-research",
        notes="7T human fMRI NSD 4 subjects (S01, S02, S05, S07) x 2 cortical encoders.",
    ),
    "m4_fev": BenchmarkSpec(
        key="m4_fev",
        hf_id="autogluon/fev_datasets",
        modality="timeseries",
        task="probabilistic_forecasting_and_zero_pair_2afc",
        num_rows=25600,
        gated="none",
        license="apache-2.0",
        notes="5th-modality Chronos-3-Base M4 WQL and zero-shot FEV-Bench MASE/WQL evaluation.",
    ),
}


def get_encoder(key: str) -> EncoderSpec:
    if key not in SOTA_ENCODERS:
        raise KeyError(f"unknown encoder key {key!r}; valid={sorted(SOTA_ENCODERS)}")
    return SOTA_ENCODERS[key]


def get_llm(key: str) -> LLMSpec:
    if key not in SOTA_LLMS:
        raise KeyError(f"unknown LLM key {key!r}; valid={sorted(SOTA_LLMS)}")
    return SOTA_LLMS[key]


def get_generator(key: str) -> GeneratorSpec:
    if key not in SOTA_GENERATORS:
        raise KeyError(f"unknown generator key {key!r}; valid={sorted(SOTA_GENERATORS)}")
    return SOTA_GENERATORS[key]


def get_benchmark(key: str) -> BenchmarkSpec:
    if key not in SOTA_BENCHMARKS:
        raise KeyError(f"unknown benchmark key {key!r}; valid={sorted(SOTA_BENCHMARKS)}")
    return SOTA_BENCHMARKS[key]


def encoders_by_modality(modality: Modality, *, ungated_only: bool = False) -> list[EncoderSpec]:
    if modality not in ("image", "video", "audio", "fmri", "timeseries"):
        raise ValueError(f"unsupported modality: {modality!r}")
    out = [
        spec
        for spec in SOTA_ENCODERS.values()
        if spec.modality == modality and (not ungated_only or spec.has_ungated_mirror)
    ]
    return sorted(out, key=lambda s: (s.params_m, s.key))


def encoder_scale_ladder(ladder: str) -> list[EncoderSpec]:
    items = [spec for spec in SOTA_ENCODERS.values() if spec.scale_ladder == ladder]
    if not items:
        valid = sorted({s.scale_ladder for s in SOTA_ENCODERS.values() if s.scale_ladder is not None})
        raise KeyError(f"unknown encoder scale ladder {ladder!r}; valid={valid}")
    return sorted(items, key=lambda s: (s.scale_rank, s.params_m))


def llm_scale_ladder(ladder: str) -> list[LLMSpec]:
    items = [spec for spec in SOTA_LLMS.values() if spec.scale_ladder == ladder]
    if not items:
        valid = sorted({s.scale_ladder for s in SOTA_LLMS.values()})
        raise KeyError(f"unknown LLM scale ladder {ladder!r}; valid={valid}")
    return sorted(items, key=lambda s: (s.params_b, s.key))


def llms_fitting_vram(
    vram_budget_gb: float,
    *,
    precision: PrecisionKind = "bf16",
    ced_b1_only: bool = False,
    ungated_only: bool = False,
) -> list[LLMSpec]:
    _require_pos_float("vram_budget_gb", vram_budget_gb)
    if precision not in ("bf16", "fp8"):
        raise ValueError(f"unsupported precision: {precision!r}")
    out = [
        spec
        for spec in SOTA_LLMS.values()
        if spec.vram_gb(precision) <= vram_budget_gb
        and (not ced_b1_only or spec.ced_b1_mid_compatible)
        and (not ungated_only or spec.ungated_hf_id is not None)
    ]
    return sorted(out, key=lambda s: (s.params_b, s.key))
