from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import List
import numpy as np
from ..models.target import TargetLM

@dataclass
class CAV:
    name: str
    vector: np.ndarray  # concept direction in hidden space

def _read_lines(path: str | Path) -> List[str]:
    return [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]

def build_cav(model: TargetLM, name: str, positives: List[str], layer: int = -1) -> CAV:
    embs = [model.embed(t, layer=layer).cpu().numpy() for t in positives]
    vec = np.mean(embs, axis=0)
    vec /= (np.linalg.norm(vec) + 1e-9)
    return CAV(name=name, vector=vec)

def sensitivity_along_cav(model: TargetLM, cav: CAV, text: str, layer: int = -1) -> float:
    h = model.embed(text, layer=layer).cpu().numpy()
    return float(np.dot(h, cav.vector))

def load_cavs_from_folder(model: TargetLM, folder: str | Path, layer: int = -1) -> List[CAV]:
    path = Path(folder)
    cavs = []
    for file in path.glob("*.txt"):
        cavs.append(build_cav(model, file.stem, _read_lines(file), layer=layer))
    return cavs
