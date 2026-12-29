import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional
from src.policy.mode_engine import PolicyEngine, PolicyMode


@dataclass
class DeploymentBundle:
    bundle_id: str
    model_name: str
    mode: str
    target_runtime: str
    weight_bits: float
    kv_cache_bits: int
    files_generated: List[str]
    config: Dict


class DeploymentPackager:
    """Generates reproducible local deployment bundles for EdgeLLM-X."""

    def export_bundle(
        self,
        model_name: str,
        mode: PolicyMode | str = PolicyMode.MODE_D,
        target_runtime: str = "llama.cpp",
        output_dir: Optional[str | Path] = None,
    ) -> DeploymentBundle:
        policy = PolicyEngine.get_policy(mode)
        bundle_id = f"{model_name.replace('/', '_')}_{policy.mode.value}_{target_runtime}".lower()

        config = {
            "bundle_id": bundle_id,
            "model_name": model_name,
            "policy_mode": policy.mode.value,
            "policy_name": policy.name,
            "target_runtime": target_runtime,
            "weight_bits": policy.default_weight_bits,
            "kv_cache_bits": policy.kv_cache_bits,
            "min_reasoning_retention_pct": policy.min_reasoning_retention_pct,
            "offline_only": True,
        }

        files_generated: List[str] = []
        if output_dir is not None:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            cfg_path = out / "edgellmx_config.json"
            cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
            files_generated.append(str(cfg_path))

            readme_path = out / "README_DEPLOY.md"
            readme_path.write_text(
                f"# EdgeLLM-X Deployment Bundle: {bundle_id}\n\n"
                f"- **Model**: `{model_name}`\n"
                f"- **Policy**: `{policy.mode.value}` ({policy.name})\n"
                f"- **Runtime**: `{target_runtime}`\n"
                f"- **Weight Bits**: `{policy.default_weight_bits}` | **KV Bits**: `{policy.kv_cache_bits}`\n",
                encoding="utf-8",
            )
            files_generated.append(str(readme_path))

        return DeploymentBundle(
            bundle_id=bundle_id,
            model_name=model_name,
            mode=policy.mode.value,
            target_runtime=target_runtime,
            weight_bits=policy.default_weight_bits,
            kv_cache_bits=policy.kv_cache_bits,
            files_generated=files_generated,
            config=config,
        )
