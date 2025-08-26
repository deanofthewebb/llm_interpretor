from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from .sae import SparseAutoencoder
from ..utils.io import save_parquet

def _make_dataset(acts: pd.DataFrame, layer: int | None = None):
    # Expecting tidy activations with columns [layer, token_idx, unit, activation]
    if layer is not None:
        acts = acts[acts["layer"] == layer]
    # Pivot to (examples x units) matrix by token occurrence; average duplicates
    mat = acts.groupby(["text", "layer", "token_idx", "unit"])["activation"].mean().unstack(fill_value=0.0)
    X = mat.to_numpy(dtype=np.float32)  # (n, d)
    return X, mat.index

def train_sae(
    acts: pd.DataFrame,
    d_code_ratio: float = 2.0,
    l1: float = 1e-3,
    lr: float = 1e-3,
    epochs: int = 5,
    batch_size: int = 256,
    layer: int | None = None,
    out_dir: str | Path = ".artifacts/run1/sae",
):
    X, index = _make_dataset(acts, layer)
    n, d_in = X.shape
    d_code = max(int(d_in * d_code_ratio), 8)
    ds = TensorDataset(torch.from_numpy(X))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sae = SparseAutoencoder(d_in, d_code).to(device)
    opt = torch.optim.AdamW(sae.parameters(), lr=lr)

    sae.train()
    for ep in range(epochs):
        pbar = tqdm(dl, desc=f"SAE epoch {ep+1}/{epochs}")
        for (xb,) in pbar:
            xb = xb.to(device)
            xhat, z = sae(xb)
            recon = torch.mean((xhat - xb)**2)
            spars = l1 * torch.mean(torch.abs(z))
            loss = recon + spars
            opt.zero_grad(); loss.backward(); opt.step()
            pbar.set_postfix({"loss": float(loss.item()), "recon": float(recon.item())})

    # Save codes for all samples
    sae.eval()
    with torch.inference_mode():
        Z = []
        for i in range(0, n, batch_size):
            xb = torch.from_numpy(X[i:i+batch_size]).to(device)
            _, z = sae(xb)
            Z.append(z.cpu())
        Z = torch.cat(Z, dim=0).numpy()

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(sae.state_dict(), out_dir / "sae.pt")

    # feature atlas: top texts per code feature
    dfZ = pd.DataFrame(Z, index=index, columns=[f"f{i}" for i in range(Z.shape[1])])
    # For each feature, take top-K rows
    atlas_rows = []
    topk = 20
    for feat in dfZ.columns:
        top = dfZ[feat].nlargest(topk)
        for (text, layer_i, tok_i), val in top.items():
            atlas_rows.append({
                "feature": feat, "text": text, "layer": int(layer_i), "token_idx": int(tok_i), "activation": float(val)
            })
    atlas = pd.DataFrame(atlas_rows)
    save_parquet(atlas, out_dir / "feature_atlas.parquet")
    return out_dir
