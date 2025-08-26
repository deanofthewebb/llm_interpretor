from __future__ import annotations
import torch
from ..models.target import TargetLM

def residual_patch_effect(
    model: TargetLM,
    source_text: str,
    target_text: str,
    layer_index: int,
    position: int = -1,
) -> dict:
    """
    Simple activation patching: replace target's hidden state at (layer, position)
    with source's corresponding hidden state and measure next-token distribution change.
    """
    with torch.inference_mode():
        src = model.forward(source_text)
        tgt = model.forward(target_text)

        src_h = src.hidden_states[layer_index][0]  # (seq, d)
        tgt_h = tgt.hidden_states[layer_index][0]

        pos = position if position >= 0 else (tgt_h.shape[0] + position)
        patched_h = tgt_h.clone()
        pos_src = min(pos, src_h.shape[0]-1)
        patched_h[pos, :] = src_h[pos_src, :]

        # Approximate: swap at final layer position for next-token logits
        final_tgt = tgt.hidden_states[-1][0]
        final_patched = final_tgt.clone()
        final_patched[pos, :] = patched_h[pos, :]

        W = model.model.lm_head.weight  # (vocab, d)
        logits_tgt = final_tgt[pos, :] @ W.T
        logits_patch = final_patched[pos, :] @ W.T

        probs_tgt = torch.softmax(logits_tgt, dim=-1)
        probs_patch = torch.softmax(logits_patch, dim=-1)
        kl = torch.sum(probs_patch * (torch.log(probs_patch + 1e-8) - torch.log(probs_tgt + 1e-8))).item()
        top_tgt = torch.topk(probs_tgt, 5)
        top_patch = torch.topk(probs_patch, 5)
        decode = model.tokenizer.decode

        return {
            "layer": layer_index,
            "position": pos,
            "kl_div": kl,
            "top_tokens_target": [(decode([i.item()]).strip(), float(p)) for p, i in zip(top_tgt.values, top_tgt.indices)],
            "top_tokens_patched": [(decode([i.item()]).strip(), float(p)) for p, i in zip(top_patch.values, top_patch.indices)],
        }
