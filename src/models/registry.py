from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

DEFAULT_ACTIVE_MODEL_ID = "qwen2.5-1.5b-instruct"


@dataclass
class ModelEntry:
    model_id: str
    name: str
    family: str
    params_b: float
    layers: int
    kv_heads: int
    head_dim: int
    context_length: int
    license: str
    architecture: str
    hf_repo: str
    recommended_quant: str
    is_custom: bool = False

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "ModelEntry":
        return cls(
            model_id=str(data["model_id"]),
            name=str(data["name"]),
            family=str(data["family"]),
            params_b=float(data["params_b"]),
            layers=int(data["layers"]),
            kv_heads=int(data["kv_heads"]),
            head_dim=int(data["head_dim"]),
            context_length=int(data["context_length"]),
            license=str(data["license"]),
            architecture=str(data["architecture"]),
            hf_repo=str(data["hf_repo"]),
            recommended_quant=str(data["recommended_quant"]),
            is_custom=bool(data.get("is_custom", False)),
        )


BUILTIN_MODELS: List[ModelEntry] = [
    # Qwen2.5
    ModelEntry("qwen2.5-0.5b-instruct", "Qwen2.5-0.5B-Instruct", "Qwen2.5", 0.49, 24, 2, 64, 32768, "Apache-2.0", "Qwen2ForCausalLM", "Qwen/Qwen2.5-0.5B-Instruct", "Q4_K_M"),
    ModelEntry("qwen2.5-1.5b-instruct", "Qwen2.5-1.5B-Instruct", "Qwen2.5", 1.54, 28, 2, 128, 32768, "Apache-2.0", "Qwen2ForCausalLM", "Qwen/Qwen2.5-1.5B-Instruct", "Q4_K_M"),
    ModelEntry("qwen2.5-3b-instruct", "Qwen2.5-3B-Instruct", "Qwen2.5", 3.09, 36, 2, 128, 32768, "Qwen-Research", "Qwen2ForCausalLM", "Qwen/Qwen2.5-3B-Instruct", "Q4_K_M"),
    ModelEntry("qwen2.5-7b-instruct", "Qwen2.5-7B-Instruct", "Qwen2.5", 7.61, 28, 4, 128, 131072, "Apache-2.0", "Qwen2ForCausalLM", "Qwen/Qwen2.5-7B-Instruct", "Q4_K_M"),
    ModelEntry("qwen2.5-14b-instruct", "Qwen2.5-14B-Instruct", "Qwen2.5", 14.7, 48, 8, 128, 131072, "Apache-2.0", "Qwen2ForCausalLM", "Qwen/Qwen2.5-14B-Instruct", "Q4_K_M"),
    ModelEntry("qwen2.5-32b-instruct", "Qwen2.5-32B-Instruct", "Qwen2.5", 32.5, 64, 8, 128, 131072, "Apache-2.0", "Qwen2ForCausalLM", "Qwen/Qwen2.5-32B-Instruct", "Q4_K_M"),
    ModelEntry("qwen2.5-72b-instruct", "Qwen2.5-72B-Instruct", "Qwen2.5", 72.7, 80, 8, 128, 131072, "Qwen", "Qwen2ForCausalLM", "Qwen/Qwen2.5-72B-Instruct", "Q4_K_M"),

    # Qwen3
    ModelEntry("qwen3-0.6b", "Qwen3-0.6B", "Qwen3", 0.60, 28, 8, 128, 32768, "Apache-2.0", "Qwen3ForCausalLM", "Qwen/Qwen3-0.6B", "Q4_K_M"),
    ModelEntry("qwen3-1.7b", "Qwen3-1.7B", "Qwen3", 1.72, 28, 8, 128, 32768, "Apache-2.0", "Qwen3ForCausalLM", "Qwen/Qwen3-1.7B", "Q4_K_M"),
    ModelEntry("qwen3-4b", "Qwen3-4B", "Qwen3", 4.02, 36, 8, 128, 32768, "Apache-2.0", "Qwen3ForCausalLM", "Qwen/Qwen3-4B", "Q4_K_M"),
    ModelEntry("qwen3-8b", "Qwen3-8B", "Qwen3", 8.19, 36, 8, 128, 131072, "Apache-2.0", "Qwen3ForCausalLM", "Qwen/Qwen3-8B", "Q4_K_M"),
    ModelEntry("qwen3-14b", "Qwen3-14B", "Qwen3", 14.8, 40, 8, 128, 131072, "Apache-2.0", "Qwen3ForCausalLM", "Qwen/Qwen3-14B", "Q4_K_M"),
    ModelEntry("qwen3-32b", "Qwen3-32B", "Qwen3", 32.8, 64, 8, 128, 131072, "Apache-2.0", "Qwen3ForCausalLM", "Qwen/Qwen3-32B", "Q4_K_M"),

    # Llama 3.1 / 3.2 / 3.3
    ModelEntry("llama-3.2-1b-instruct", "Llama-3.2-1B-Instruct", "Llama-3.2", 1.24, 16, 8, 64, 131072, "Llama-3.2", "LlamaForCausalLM", "meta-llama/Llama-3.2-1B-Instruct", "Q4_K_M"),
    ModelEntry("llama-3.2-3b-instruct", "Llama-3.2-3B-Instruct", "Llama-3.2", 3.21, 28, 8, 128, 131072, "Llama-3.2", "LlamaForCausalLM", "meta-llama/Llama-3.2-3B-Instruct", "Q4_K_M"),
    ModelEntry("llama-3.1-8b-instruct", "Llama-3.1-8B-Instruct", "Llama-3.1", 8.03, 32, 8, 128, 131072, "Llama-3.1", "LlamaForCausalLM", "meta-llama/Llama-3.1-8B-Instruct", "Q4_K_M"),
    ModelEntry("llama-3.1-70b-instruct", "Llama-3.1-70B-Instruct", "Llama-3.1", 70.6, 80, 8, 128, 131072, "Llama-3.1", "LlamaForCausalLM", "meta-llama/Llama-3.1-70B-Instruct", "Q4_K_M"),
    ModelEntry("llama-3.3-70b-instruct", "Llama-3.3-70B-Instruct", "Llama-3.3", 70.6, 80, 8, 128, 131072, "Llama-3.3", "LlamaForCausalLM", "meta-llama/Llama-3.3-70B-Instruct", "Q4_K_M"),

    # Gemma 2 & Gemma 3
    ModelEntry("gemma-2-2b-it", "Gemma-2-2B-IT", "Gemma-2", 2.61, 26, 4, 256, 8192, "Gemma", "Gemma2ForCausalLM", "google/gemma-2-2b-it", "Q4_K_M"),
    ModelEntry("gemma-2-9b-it", "Gemma-2-9B-IT", "Gemma-2", 9.24, 42, 8, 256, 8192, "Gemma", "Gemma2ForCausalLM", "google/gemma-2-9b-it", "Q4_K_M"),
    ModelEntry("gemma-2-27b-it", "Gemma-2-27B-IT", "Gemma-2", 27.2, 46, 16, 128, 8192, "Gemma", "Gemma2ForCausalLM", "google/gemma-2-27b-it", "Q4_K_M"),
    ModelEntry("gemma-3-1b-it", "Gemma-3-1B-IT", "Gemma-3", 1.00, 26, 1, 256, 32768, "Gemma", "Gemma3ForCausalLM", "google/gemma-3-1b-it", "Q4_K_M"),
    ModelEntry("gemma-3-4b-it", "Gemma-3-4B-IT", "Gemma-3", 4.30, 34, 4, 256, 131072, "Gemma", "Gemma3ForConditionalGeneration", "google/gemma-3-4b-it", "Q4_K_M"),
    ModelEntry("gemma-3-12b-it", "Gemma-3-12B-IT", "Gemma-3", 12.2, 48, 8, 256, 131072, "Gemma", "Gemma3ForConditionalGeneration", "google/gemma-3-12b-it", "Q4_K_M"),
    ModelEntry("gemma-3-27b-it", "Gemma-3-27B-IT", "Gemma-3", 27.4, 62, 16, 128, 131072, "Gemma", "Gemma3ForConditionalGeneration", "google/gemma-3-27b-it", "Q4_K_M"),

    # Phi-3 & Phi-4
    ModelEntry("phi-3-mini-4k-instruct", "Phi-3-Mini-3.8B-Instruct", "Phi-3", 3.82, 32, 32, 96, 4096, "MIT", "Phi3ForCausalLM", "microsoft/Phi-3-mini-4k-instruct", "Q4_K_M"),
    ModelEntry("phi-4-14b", "Phi-4-14B", "Phi-4", 14.7, 40, 10, 128, 16384, "MIT", "Phi3ForCausalLM", "microsoft/phi-4", "Q4_K_M"),

    # DeepSeek-R1-Distill
    ModelEntry("deepseek-r1-distill-qwen-1.5b", "DeepSeek-R1-Distill-Qwen-1.5B", "DeepSeek-R1-Distill", 1.78, 28, 2, 128, 131072, "MIT", "Qwen2ForCausalLM", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "Q4_K_M"),
    ModelEntry("deepseek-r1-distill-qwen-7b", "DeepSeek-R1-Distill-Qwen-7B", "DeepSeek-R1-Distill", 7.61, 28, 4, 128, 131072, "MIT", "Qwen2ForCausalLM", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "Q4_K_M"),
    ModelEntry("deepseek-r1-distill-llama-8b", "DeepSeek-R1-Distill-Llama-8B", "DeepSeek-R1-Distill", 8.03, 32, 8, 128, 131072, "MIT", "LlamaForCausalLM", "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "Q4_K_M"),
    ModelEntry("deepseek-r1-distill-qwen-14b", "DeepSeek-R1-Distill-Qwen-14B", "DeepSeek-R1-Distill", 14.8, 48, 8, 128, 131072, "MIT", "Qwen2ForCausalLM", "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B", "Q4_K_M"),
    ModelEntry("deepseek-r1-distill-qwen-32b", "DeepSeek-R1-Distill-Qwen-32B", "DeepSeek-R1-Distill", 32.8, 64, 8, 128, 131072, "MIT", "Qwen2ForCausalLM", "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B", "Q4_K_M"),

    # SmolLM2, TinyLlama, Mistral, Mixtral, BitNet
    ModelEntry("smollm2-135m-instruct", "SmolLM2-135M-Instruct", "SmolLM2", 0.135, 30, 3, 64, 8192, "Apache-2.0", "LlamaForCausalLM", "HuggingFaceTB/SmolLM2-135M-Instruct", "Q8_0"),
    ModelEntry("smollm2-360m-instruct", "SmolLM2-360M-Instruct", "SmolLM2", 0.362, 32, 5, 64, 8192, "Apache-2.0", "LlamaForCausalLM", "HuggingFaceTB/SmolLM2-360M-Instruct", "Q8_0"),
    ModelEntry("smollm2-1.7b-instruct", "SmolLM2-1.7B-Instruct", "SmolLM2", 1.71, 24, 32, 64, 8192, "Apache-2.0", "LlamaForCausalLM", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "Q4_K_M"),
    ModelEntry("tinyllama-1.1b-chat", "TinyLlama-1.1B-Chat-v1.0", "TinyLlama", 1.10, 22, 4, 64, 2048, "Apache-2.0", "LlamaForCausalLM", "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "Q4_K_M"),
    ModelEntry("mistral-7b-instruct-v0.3", "Mistral-7B-Instruct-v0.3", "Mistral", 7.25, 32, 8, 128, 32768, "Apache-2.0", "MistralForCausalLM", "mistralai/Mistral-7B-Instruct-v0.3", "Q4_K_M"),
    ModelEntry("mixtral-8x7b-instruct-v0.1", "Mixtral-8x7B-Instruct-v0.1", "Mixtral", 46.7, 32, 8, 128, 32768, "Apache-2.0", "MixtralForCausalLM", "mistralai/Mixtral-8x7B-Instruct-v0.1", "Q4_K_M"),
    ModelEntry("bitnet-b1.58-2b-4t", "BitNet-b1.58-2B-4T", "BitNet", 2.40, 30, 5, 128, 4096, "MIT", "BitNetForCausalLM", "microsoft/bitnet-b1.58-2B-4T", "i2_s"),
]


class ModelRegistry:
    """Persistent open-weight model registry with custom model registration and active model tracking."""

    def __init__(self, storage_path: Optional[Path] = None) -> None:
        env_path = os.environ.get("EDGELLMX_REGISTRY_PATH")
        self.storage_path = Path(storage_path) if storage_path else (
            Path(env_path) if env_path else Path.home() / ".edgellmx" / "model_registry.json"
        )
        self._builtin: Dict[str, ModelEntry] = {m.model_id: m for m in BUILTIN_MODELS}
        self._custom: Dict[str, ModelEntry] = {}
        self._active_model_id: str = DEFAULT_ACTIVE_MODEL_ID
        self._load()

    def _load(self) -> None:
        if not self.storage_path.exists():
            return
        try:
            data = json.loads(self.storage_path.read_text(encoding="utf-8"))
            self._custom = {
                item["model_id"]: ModelEntry.from_dict({**item, "is_custom": True})
                for item in data.get("custom_models", [])
            }
            active_id = data.get("active_model_id", DEFAULT_ACTIVE_MODEL_ID)
            if active_id in self._builtin or active_id in self._custom:
                self._active_model_id = active_id
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            self._custom = {}
            self._active_model_id = DEFAULT_ACTIVE_MODEL_ID

    def _save(self) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "active_model_id": self._active_model_id,
            "custom_models": [m.to_dict() for m in self._custom.values()],
        }
        self.storage_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def list_models(
        self,
        family: Optional[str] = None,
        max_params_b: Optional[float] = None,
        search: Optional[str] = None,
    ) -> List[ModelEntry]:
        all_models = list(self._builtin.values()) + list(self._custom.values())
        results: List[ModelEntry] = []
        fam_q = family.strip().lower() if family else None
        search_q = search.strip().lower() if search else None

        for m in all_models:
            if fam_q and fam_q not in m.family.lower():
                continue
            if max_params_b is not None and m.params_b > max_params_b:
                continue
            if search_q:
                haystack = " ".join([
                    m.model_id,
                    m.name,
                    m.family,
                    m.architecture,
                    m.hf_repo,
                    m.license,
                ]).lower()
                if search_q not in haystack:
                    continue
            results.append(m)
        return results

    def list_families(self) -> List[str]:
        seen = []
        for m in list(self._builtin.values()) + list(self._custom.values()):
            if m.family not in seen:
                seen.append(m.family)
        return seen

    def get_model(self, model_id: str) -> Optional[ModelEntry]:
        if model_id in self._builtin:
            return self._builtin[model_id]
        return self._custom.get(model_id)

    def get_active_model(self) -> ModelEntry:
        model = self.get_model(self._active_model_id)
        if model is None:
            self._active_model_id = DEFAULT_ACTIVE_MODEL_ID
            model = self._builtin[DEFAULT_ACTIVE_MODEL_ID]
        return model

    def set_active_model(self, model_id: str) -> ModelEntry:
        model = self.get_model(model_id)
        if model is None:
            raise KeyError(f"Model '{model_id}' not found in registry.")
        self._active_model_id = model_id
        self._save()
        return model

    def register_custom_model(self, entry: ModelEntry) -> ModelEntry:
        model_id = entry.model_id.strip()
        if not model_id:
            raise ValueError("model_id cannot be empty.")
        if model_id in self._builtin:
            raise ValueError(f"Cannot overwrite built-in model '{model_id}'.")
        custom_entry = ModelEntry(
            model_id=model_id,
            name=entry.name.strip() or model_id,
            family=entry.family.strip() or "Custom",
            params_b=float(entry.params_b),
            layers=int(entry.layers),
            kv_heads=int(entry.kv_heads),
            head_dim=int(entry.head_dim),
            context_length=int(entry.context_length),
            license=entry.license.strip() or "Custom",
            architecture=entry.architecture.strip() or "CustomForCausalLM",
            hf_repo=entry.hf_repo.strip() or model_id,
            recommended_quant=entry.recommended_quant.strip() or "Q4_K_M",
            is_custom=True,
        )
        self._custom[model_id] = custom_entry
        self._save()
        return custom_entry

    def delete_custom_model(self, model_id: str) -> bool:
        if model_id in self._builtin:
            raise ValueError(f"Cannot delete built-in model '{model_id}'.")
        if model_id not in self._custom:
            return False
        del self._custom[model_id]
        if self._active_model_id == model_id:
            self._active_model_id = DEFAULT_ACTIVE_MODEL_ID
        self._save()
        return True
