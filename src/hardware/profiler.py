"""Hardware Intelligence Engine: probes host CPU, RAM, disk, and accelerators."""
from dataclasses import dataclass, asdict
import json
import os
import platform
import shutil
import torch


@dataclass
class HardwareProfile:
    os_platform: str
    cpu_arch: str
    logical_cores: int
    ram_total_gb: float
    ram_available_gb: float
    disk_free_gb: float
    cuda_available: bool
    torch_version: str
    recommended_backend: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


@dataclass
class HardwarePreset:
    id: str
    name: str
    total_ram_mb: float
    os_reservation_mb: float
    usable_ram_mb: float
    cpu_cores: int
    has_gpu: bool = False
    vram_mb: float = 0.0
    memory_bandwidth_gb_s: float = 20.0
    recommended_mode: str = "MODE_D"


HARDWARE_PRESETS = {
    "2gb-extreme-edge": HardwarePreset(
        id="2gb-extreme-edge",
        name="2 GB Extreme-Edge Laptop",
        total_ram_mb=2048.0,
        os_reservation_mb=800.0,
        usable_ram_mb=1248.0,
        cpu_cores=2,
        has_gpu=False,
        vram_mb=0.0,
        memory_bandwidth_gb_s=20.0,
        recommended_mode="MODE_H",
    ),
}


def get_hardware_presets() -> list[dict]:
    return [asdict(p) for p in HARDWARE_PRESETS.values()]


def get_2gb_extreme_edge_recommendation() -> dict:
    preset = HARDWARE_PRESETS["2gb-extreme-edge"]
    return {
        "preset_id": preset.id,
        "hardware_profile": asdict(preset),
        "mode": "MODE_H",
        "path": "Path B: Modular Intelligence",
        "recommended_models": [
            "SmolLM2-360M-Instruct",
            "Qwen2.5-0.5B-Instruct",
            "Qwen3-0.6B",
            "SmolLM2-135M-Instruct",
        ],
        "kv_cache": {
            "method": "KIVI 2-bit KV",
            "attention_sinks": "StreamingLLM",
        },
        "math_engine": "PAL (Program-Aided Language Models) deterministic math",
        "knowledge_engine": "BM25 offline knowledge",
    }


def probe_hardware(path: str = ".") -> HardwareProfile:
    ram_total, ram_avail = 0.0, 0.0
    try:
        import psutil
        vm = psutil.virtual_memory()
        ram_total = round(vm.total / 1e9, 2)
        ram_avail = round(vm.available / 1e9, 2)
    except Exception:
        pass
    du = shutil.disk_usage(path)
    cuda = torch.cuda.is_available()
    backend = "cuda_marlin" if cuda else "cpu_torch_simd"
    return HardwareProfile(
        os_platform=platform.platform(),
        cpu_arch=platform.processor() or platform.machine(),
        logical_cores=os.cpu_count() or 1,
        ram_total_gb=ram_total,
        ram_available_gb=ram_avail,
        disk_free_gb=round(du.free / 1e9, 2),
        cuda_available=cuda,
        torch_version=torch.__version__,
        recommended_backend=backend,
    )
