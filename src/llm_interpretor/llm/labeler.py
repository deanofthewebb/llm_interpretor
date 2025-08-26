from __future__ import annotations
from typing import Dict, List
import json
import pandas as pd
from .llm_client import LLMClient

PROMPT_TEMPLATE = """You are labeling internal features of a language model.
Given up to {k} text snippets that strongly activate a unit/feature, produce:
1) A concise NAME (<=6 words) for the concept.
2) A one-sentence DESCRIPTION.
3) Three POSITIVE test sentences that should activate it.
4) Three NEGATIVE test sentences that should not.

Respond as JSON with keys: name, description, positives, negatives.
Snippets:
{snippets}
"""

def label_topk(df_acts: pd.DataFrame, topk: int = 50, per_feature: int = 20, layer: int | None = None, model_name: str | None = None) -> List[Dict]:
    """
    For each (layer, unit) pair, collect the top-K activation texts and ask an LLM to label the concept.
    Returns a list of dict records.
    """
    if layer is not None:
        df_acts = df_acts[df_acts["layer"] == layer]

    # Take topk per unit by activation
    df_sorted = df_acts.sort_values("activation", ascending=False)
    grouped = df_sorted.groupby(["layer", "unit"])
    records = []
    llm = LLMClient(model=model_name)

    for (layer_i, unit_i), g in grouped:
        snippets = list(dict.fromkeys(g["text"].tolist()))[:per_feature]
        if not snippets: 
            continue
        prompt = PROMPT_TEMPLATE.format(k=len(snippets), snippets="\n".join(f"- {s}" for s in snippets))
        out = llm.chat(
            system="Be accurate and brief. Output strict JSON.",
            user=prompt
        )
        try:
            payload = json.loads(out)
        except Exception:
            payload = {"name": "Unclear", "description": out, "positives": [], "negatives": []}

        payload.update({"layer": int(layer_i), "unit": int(unit_i), "n_snippets": len(snippets)})
        records.append(payload)
        if len(records) >= topk:
            break
    return records
