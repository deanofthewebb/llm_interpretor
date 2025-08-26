from __future__ import annotations
from typing import Dict
import torch
from captum.attr import IntegratedGradients
from ..models.target import TargetLM

def token_level_integrated_gradients(model: TargetLM, prompt: str, target_pos: int = -1, steps: int = 32) -> Dict:
    """
    Compute token-level Integrated Gradients attribution over **embeddings**
    w.r.t. next-token probability at target position.
    """
    tokenizer = model.tokenizer
    lm = model.model
    device = lm.device

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]
    # Embed tokens
    embeds = lm.transformer.wte(input_ids).detach()  # (1, seq, hidden)
    embeds.requires_grad_(True)

    # Baseline: zero embeddings (or could use average embedding)
    baseline = torch.zeros_like(embeds)

    def forward_func(e):
        out = lm(inputs_embeds=e, output_hidden_states=False)
        pos = target_pos if target_pos >= 0 else e.shape[1]-1
        logits = out.logits[:, pos, :]  # (1, vocab)
        probs = torch.softmax(logits, dim=-1)
        top = probs.max(dim=-1).values  # (1,)
        return top

    ig = IntegratedGradients(forward_func)
    attributions, delta = ig.attribute(inputs=embeds, baselines=baseline, n_steps=steps, return_convergence_delta=True)
    # Sum over hidden dimension -> per-token attribution
    token_attr = attributions.sum(dim=-1).detach().cpu().numpy()[0].tolist()
    tokens = [tokenizer.decode([tid]) for tid in input_ids[0]]
    return {"tokens": tokens, "attr": token_attr, "delta": float(delta[0].item())}
