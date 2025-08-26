from __future__ import annotations
from fastapi import FastAPI
from pydantic import BaseModel
from ..models.target import TargetLM
from ..instrumentation.collector import collect_activations
from ..instrumentation.patching import residual_patch_effect

app = FastAPI(title="llm_interpretor API")

_model = None

def get_model():
    global _model
    if _model is None:
        _model = TargetLM()
    return _model

class IngestReq(BaseModel):
    texts: list[str]
    topk_per_unit: int = 10

@app.post("/ingest")
def ingest(req: IngestReq):
    m = get_model()
    df = collect_activations(m, req.texts, topk_per_unit=req.topk_per_unit)
    return {"rows": len(df), "columns": list(df.columns)}

class PatchReq(BaseModel):
    source: str
    target: str
    layer: int
    position: int = -1

@app.post("/patch")
def patch(req: PatchReq):
    m = get_model()
    out = residual_patch_effect(m, req.source, req.target, req.layer, req.position)
    return out
