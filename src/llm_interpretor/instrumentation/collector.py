from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, List
import numpy as np
import pandas as pd
from tqdm import tqdm
from ..models.target import TargetLM
from ..utils.io import save_parquet

@dataclass
class ActivationRecord:
    text: str
    layer: int
    token_idx: int
    unit: int
    activation: float

def collect_activations(
    model: TargetLM,
    texts: Iterable[str],
    layers: List[int] | None = None,
    take_abs: bool = True,
    topk_per_unit: int = 10,
    out_path: str | None = None,
) -> pd.DataFrame:
    """
    For each text, capture hidden states; for each unit (dim) at selected layers,
    keep top-K token activations.
    Produces a tidy frame: [text, layer, token_idx, unit, activation]
    """
    rows: list[ActivationRecord] = []
    # Peek to infer number of layers
    first_text = next(iter(texts)) if not isinstance(texts, list) else texts[0]
    first = model.forward(first_text)
    L = len(first.hidden_states)
    selected_layers = layers or list(range(L))
    del first

    for text in tqdm(texts, desc="Collecting"):
        outs = model.forward(text)
        for layer in selected_layers:
            H = outs.hidden_states[layer][0].cpu().numpy()  # (seq, dim)
            A = np.abs(H) if take_abs else H
            # For each unit (dimension), pick top-k tokens
            topk_idx = np.argpartition(A, -topk_per_unit, axis=0)[-topk_per_unit:]
            for k_row in range(topk_idx.shape[0]):
                t_idx = topk_idx[k_row]                      # (dim,)
                acts = A[t_idx, np.arange(A.shape[1])]
                for unit, (tok_i, act) in enumerate(zip(t_idx, acts)):
                    rows.append(ActivationRecord(text, layer, int(tok_i), unit, float(act)))

    df = pd.DataFrame([r.__dict__ for r in rows])
    if out_path:
        save_parquet(df, out_path)
    return df
