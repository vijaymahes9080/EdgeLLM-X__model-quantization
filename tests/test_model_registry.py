import json
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.cli import main as cli_main
from src.models.registry import BUILTIN_MODELS, DEFAULT_ACTIVE_MODEL_ID, ModelEntry, ModelRegistry
from src.studio import api as studio_api


def test_builtin_models_coverage():
    with tempfile.TemporaryDirectory() as tmpdir:
        reg = ModelRegistry(storage_path=Path(tmpdir) / "reg.json")
        models = reg.list_models()
        assert len(models) == len(BUILTIN_MODELS)
        families = set(reg.list_families())
        for expected in [
            "Qwen2.5", "Qwen3", "Llama-3.1", "Llama-3.2", "Llama-3.3",
            "Gemma-2", "Gemma-3", "Phi-3", "Phi-4", "DeepSeek-R1-Distill",
            "SmolLM2", "TinyLlama", "Mistral", "Mixtral", "BitNet",
        ]:
            assert expected in families

        for m in models:
            assert m.params_b > 0
            assert m.layers > 0
            assert m.kv_heads > 0
            assert m.head_dim > 0
            assert m.context_length > 0
            assert m.hf_repo
            assert m.recommended_quant


def test_registry_filtering_and_persistence():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = Path(tmpdir) / "reg.json"
        reg = ModelRegistry(storage_path=store)

        qwen3 = reg.list_models(family="Qwen3")
        assert len(qwen3) == 6

        small = reg.list_models(max_params_b=1.5)
        assert all(m.params_b <= 1.5 for m in small)
        assert any(m.model_id == "smollm2-135m-instruct" for m in small)

        ds = reg.list_models(search="DeepSeek-R1")
        assert len(ds) == 5

        # Register custom model
        custom = ModelEntry(
            model_id="custom-edge-2b",
            name="Custom-Edge-2B",
            family="Custom",
            params_b=2.0,
            layers=24,
            kv_heads=4,
            head_dim=128,
            context_length=8192,
            license="Apache-2.0",
            architecture="LlamaForCausalLM",
            hf_repo="local/custom-edge-2b",
            recommended_quant="Q4_K_M",
        )
        saved = reg.register_custom_model(custom)
        assert saved.is_custom is True

        # Select custom model as active and verify persistence across reload
        reg.set_active_model("custom-edge-2b")
        reg2 = ModelRegistry(storage_path=store)
        assert reg2.get_active_model().model_id == "custom-edge-2b"
        assert reg2.get_model("custom-edge-2b") is not None

        # Deleting active custom model resets active to default
        assert reg2.delete_custom_model("custom-edge-2b") is True
        assert reg2.get_active_model().model_id == DEFAULT_ACTIVE_MODEL_ID

        # Edge cases
        with pytest.raises(ValueError):
            reg2.delete_custom_model("qwen2.5-1.5b-instruct")
        with pytest.raises(ValueError):
            reg2.register_custom_model(BUILTIN_MODELS[0])
        with pytest.raises(KeyError):
            reg2.set_active_model("non-existent-model")


def test_studio_models_api_endpoints(monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        test_reg = ModelRegistry(storage_path=Path(tmpdir) / "api_reg.json")
        monkeypatch.setattr(studio_api, "_model_registry", test_reg)
        client = TestClient(studio_api.app)

        res = client.get("/api/v1/models?family=Qwen3&max_params_b=5")
        assert res.status_code == 200
        data = res.json()
        assert data["total"] == 3  # 0.6B, 1.7B, 4B

        sel = client.post("/api/v1/models/select", json={"model_id": "gemma-3-1b-it"})
        assert sel.status_code == 200
        assert sel.json()["active_model_id"] == "gemma-3-1b-it"

        reg_res = client.post("/api/v1/models/register", json={
            "model_id": "my-local-model",
            "name": "My Local Model",
            "family": "Custom",
            "params_b": 1.2,
            "layers": 20,
            "kv_heads": 4,
            "head_dim": 64,
            "context_length": 4096,
            "hf_repo": "local/my-local-model",
            "recommended_quant": "Q4_K_M",
        })
        assert reg_res.status_code == 200
        assert reg_res.json()["registered"] is True

        del_res = client.delete("/api/v1/models/my-local-model")
        assert del_res.status_code == 200
        assert del_res.json()["deleted"] is True


def test_cli_models_list_and_select(monkeypatch, capsys):
    with tempfile.TemporaryDirectory() as tmpdir:
        monkeypatch.setenv("EDGELLMX_REGISTRY_PATH", str(Path(tmpdir) / "cli_reg.json"))
        rc = cli_main(["models", "list", "--family", "SmolLM2"])
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["total"] == 3

        rc2 = cli_main(["models", "select", "phi-4-14b"])
        assert rc2 == 0
        out2 = json.loads(capsys.readouterr().out)
        assert out2["active_model_id"] == "phi-4-14b"
