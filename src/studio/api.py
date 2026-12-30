from dataclasses import asdict
from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.hardware.profiler import (
    probe_hardware,
    get_hardware_presets,
    get_2gb_extreme_edge_recommendation,
)
from src.optimization.pareto import pareto_frontier
from src.policy import (
    HardwareEnvelope,
    ModelSpec,
    PhysicalFeasibilityEngine,
    PolicyEngine,
    PolicyMode,
    QualityGateEngine,
)
from src.offline_intel import (
    KnowledgeDocument,
    LocalKnowledgeEngine,
    OfflineIntelligenceRouter,
)
from src.models import ModelEntry, ModelRegistry
from src.studio.packager import DeploymentPackager

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="EDGE-LLM-X Optimization Studio",
    version="0.1.0",
    description="Local-first hardware-aware LLM optimization & offline intelligence studio.",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_feasibility_engine = PhysicalFeasibilityEngine()
_quality_gate_engine = QualityGateEngine()
_knowledge_engine = LocalKnowledgeEngine()
_offline_router = OfflineIntelligenceRouter(knowledge_engine=_knowledge_engine)
_packager = DeploymentPackager()
_model_registry = ModelRegistry()


class FeasibilityRequest(BaseModel):
    model_name: str = "Qwen2.5-1.5B-Instruct"
    param_count_b: float = Field(1.5, gt=0)
    context_length: int = Field(4096, gt=0)
    num_layers: int = Field(28, gt=0)
    kv_heads: int = Field(2, gt=0)
    head_dim: int = Field(128, gt=0)
    mode: PolicyMode = PolicyMode.MODE_D
    available_ram_mb: Optional[float] = None
    memory_bandwidth_gb_s: float = Field(40.0, gt=0)


class QualityGateRequest(BaseModel):
    mode: PolicyMode = PolicyMode.MODE_D
    reasoning_retention_pct: float = Field(95.0, ge=0, le=100)
    perplexity_delta_pct: float = Field(3.0, ge=0)
    is_feasible: bool = True


class ParetoPointIn(BaseModel):
    name: str
    memory_mb: float = Field(..., gt=0)
    latency_ms: float = Field(..., gt=0)
    error_metric: float = Field(..., ge=0)
    energy_mj: float = Field(..., ge=0)


class ParetoRequest(BaseModel):
    points: List[ParetoPointIn]


class OfflineQueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(3, ge=1, le=20)
    use_vector: bool = True


class KnowledgeDocIn(BaseModel):
    doc_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)
    source: str = "local"


class PackageExportRequest(BaseModel):
    model_name: str = "Qwen2.5-1.5B-Instruct"
    mode: PolicyMode = PolicyMode.MODE_D
    target_runtime: str = "llama.cpp"
    output_dir: Optional[str] = None


class ModelSelectRequest(BaseModel):
    model_id: str = Field(..., min_length=1)


class ModelRegisterRequest(BaseModel):
    model_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    family: str = "Custom"
    params_b: float = Field(..., gt=0)
    layers: int = Field(32, gt=0)
    kv_heads: int = Field(8, gt=0)
    head_dim: int = Field(128, gt=0)
    context_length: int = Field(8192, gt=0)
    license: str = "Apache-2.0"
    architecture: str = "LlamaForCausalLM"
    hf_repo: str = ""
    recommended_quant: str = "Q4_K_M"


@app.get("/")
def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Studio UI not found.")
    return FileResponse(str(index_path))


@app.get("/health")
def health():
    return {"status": "ok", "service": "edgellmx-studio", "offline_only": True}


@app.get("/api/v1/hardware/profile")
def get_hardware_profile():
    profile = probe_hardware()
    return asdict(profile)


@app.get("/api/v1/hardware/presets")
def list_hardware_presets():
    return get_hardware_presets()


@app.get("/api/v1/presets/2gb-extreme-edge")
def get_2gb_extreme_edge_preset():
    return get_2gb_extreme_edge_recommendation()


@app.get("/api/v1/policies")
def list_policies():
    return [asdict(p) for p in PolicyEngine.list_policies()]


@app.post("/api/v1/feasibility/evaluate")
def evaluate_feasibility(req: FeasibilityRequest):
    hw_prof = probe_hardware()
    avail_mb = req.available_ram_mb if req.available_ram_mb is not None else hw_prof.ram_available_gb * 1024.0
    hw = HardwareEnvelope(
        device_name=hw_prof.os_platform,
        available_ram_mb=avail_mb,
        total_ram_mb=hw_prof.ram_total_gb * 1024.0,
        cpu_cores=hw_prof.logical_cores,
        has_gpu=hw_prof.cuda_available,
        vram_mb=0.0,
        memory_bandwidth_gb_s=req.memory_bandwidth_gb_s,
    )
    model = ModelSpec(
        name=req.model_name,
        param_count_b=req.param_count_b,
        context_length=req.context_length,
        num_layers=req.num_layers,
        kv_heads=req.kv_heads,
        head_dim=req.head_dim,
    )
    res = _feasibility_engine.evaluate(hw, model, mode=req.mode)
    return asdict(res)


@app.post("/api/v1/quality-gate/evaluate")
def evaluate_quality_gate(req: QualityGateRequest):
    res = _quality_gate_engine.evaluate(
        mode=req.mode,
        reasoning_retention_pct=req.reasoning_retention_pct,
        perplexity_delta_pct=req.perplexity_delta_pct,
        is_feasible=req.is_feasible,
    )
    return asdict(res)


@app.post("/api/v1/pareto/frontier")
def compute_pareto_frontier(req: ParetoRequest):
    pts = [p.model_dump() for p in req.points]
    frontier = pareto_frontier(pts, minimize_keys=["memory_mb", "latency_ms", "error_metric", "energy_mj"])
    return {
        "total_points": len(pts),
        "frontier_count": len(frontier),
        "frontier": frontier,
    }


@app.post("/api/v1/offline/knowledge")
def add_knowledge_docs(docs: List[KnowledgeDocIn]):
    kd_list = [KnowledgeDocument(**d.model_dump()) for d in docs]
    added = _knowledge_engine.add_documents(kd_list, persist=False)
    return {"added": added, "total_documents": len(_knowledge_engine.documents)}


@app.post("/api/v1/offline/query")
def query_offline_intel(req: OfflineQueryRequest):
    res = _offline_router.route_query(req.query, top_k=req.top_k, use_vector=req.use_vector)
    return asdict(res)


@app.post("/api/v1/package/export")
def export_deployment_package(req: PackageExportRequest):
    bundle = _packager.export_bundle(
        model_name=req.model_name,
        mode=req.mode,
        target_runtime=req.target_runtime,
        output_dir=req.output_dir,
    )
    return asdict(bundle)


@app.get("/api/v1/models")
def list_models(
    family: Optional[str] = None,
    max_params_b: Optional[float] = None,
    search: Optional[str] = None,
):
    models = _model_registry.list_models(family=family, max_params_b=max_params_b, search=search)
    active = _model_registry.get_active_model()
    return {
        "active_model_id": active.model_id,
        "active_model": active.to_dict(),
        "total": len(models),
        "families": _model_registry.list_families(),
        "models": [m.to_dict() for m in models],
    }


@app.post("/api/v1/models/select")
def select_active_model(req: ModelSelectRequest):
    try:
        model = _model_registry.set_active_model(req.model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {"active_model_id": model.model_id, "model": model.to_dict()}


@app.post("/api/v1/models/register")
def register_custom_model(req: ModelRegisterRequest):
    try:
        entry = ModelEntry(
            model_id=req.model_id,
            name=req.name,
            family=req.family,
            params_b=req.params_b,
            layers=req.layers,
            kv_heads=req.kv_heads,
            head_dim=req.head_dim,
            context_length=req.context_length,
            license=req.license,
            architecture=req.architecture,
            hf_repo=req.hf_repo or req.model_id,
            recommended_quant=req.recommended_quant,
            is_custom=True,
        )
        saved = _model_registry.register_custom_model(entry)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"registered": True, "model": saved.to_dict()}


@app.delete("/api/v1/models/{model_id}")
def delete_custom_model(model_id: str):
    try:
        deleted = _model_registry.delete_custom_model(model_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Custom model '{model_id}' not found.")
    return {
        "deleted": True,
        "model_id": model_id,
        "active_model_id": _model_registry.get_active_model().model_id,
    }
