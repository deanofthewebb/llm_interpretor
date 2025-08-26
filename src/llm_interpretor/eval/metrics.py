from __future__ import annotations
from typing import Dict
import numpy as np
import pandas as pd

def explanation_precision(df_acts: pd.DataFrame, labeled: Dict, match_fn) -> float:
    """
    Example scoring: among top activations for a (layer,unit), what fraction match the label?
    `match_fn(text: str, label: Dict) -> bool` should return True if text fits concept.
    """
    lu = (labeled["layer"], labeled["unit"])
    g = df_acts[(df_acts["layer"] == lu[0]) & (df_acts["unit"] == lu[1])].sort_values("activation", ascending=False).head(50)
    if len(g) == 0:
        return np.nan
    hits = sum(match_fn(t, labeled) for t in g["text"])
    return hits / len(g)

def patch_effect_size(patch_result: Dict) -> float:
    """KL divergence as a magnitude of intervention effect."""
    return float(patch_result.get("kl_div", 0.0))
