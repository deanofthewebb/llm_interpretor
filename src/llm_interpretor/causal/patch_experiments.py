from __future__ import annotations
from ..models.target import TargetLM
from ..instrumentation.patching import residual_patch_effect

def run_basic_patch(model: TargetLM, src: str, tgt: str, layer: int, position: int = -1):
    return residual_patch_effect(model, src, tgt, layer, position)
