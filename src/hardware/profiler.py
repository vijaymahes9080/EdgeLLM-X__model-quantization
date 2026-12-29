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
