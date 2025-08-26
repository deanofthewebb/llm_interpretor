from __future__ import annotations
import json
from pathlib import Path
import typer
import pandas as pd
from .config import ModelConfig
from .models.target import TargetLM
from .instrumentation.collector import collect_activations
from .features.feature_store import FeatureStore
from .features.sae_train import train_sae
from .llm.labeler import label_topk
from .attribution.integrated_gradients import token_level_integrated_gradients
from .causal.patch_experiments import run_basic_patch
from .eval.report import render_report
from .utils.io import ensure_dir, save_json, load_parquet

app = typer.Typer(add_completion=False, name="llm-interpretor")

@app.command()
def ingest(
    model: str = typer.Option("sshleifer/tiny-gpt2"),
    texts: Path = typer.Option(..., help="Path to a .txt file with one text per line"),
    out: Path = typer.Option(".artifacts/run1"),
    topk_per_unit: int = typer.Option(10)
):
    cfg = ModelConfig(name=model)
    m = TargetLM(cfg.name, device=cfg.device)
    lines = [l.strip() for l in Path(texts).read_text(encoding="utf-8").splitlines() if l.strip()]
    df = collect_activations(m, lines, topk_per_unit=topk_per_unit, out_path=str(out / "activations.parquet"))
    FeatureStore(out).write_activations(df)
    typer.echo(f"Saved activations: {out/'activations.parquet'} (rows={len(df)})")

@app.command(name="sae-train")
def sae_train_cmd(
    acts: Path = typer.Option(".artifacts/run1/activations.parquet"),
    out: Path = typer.Option(".artifacts/run1/sae")
):
    df = load_parquet(acts)
    out_dir = train_sae(df, out_dir=out)
    typer.echo(f"Saved SAE and atlas to {out_dir}")

@app.command()
def label(
    acts: Path = typer.Option(".artifacts/run1/activations.parquet"),
    topk: int = typer.Option(50),
    out: Path = typer.Option(".artifacts/run1/labels.jsonl"),
    model_name: str = typer.Option(None, help="Override LITELLM_MODEL for labeling")
):
    df = load_parquet(acts)
    recs = label_topk(df, topk=topk, model_name=model_name)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    typer.echo(f"Wrote {len(recs)} labels -> {out}")

@app.command()
def attributions(
    prompt: str = typer.Option(...),
    out: Path = typer.Option(".artifacts/run1/attrs.json"),
    model: str = typer.Option("sshleifer/tiny-gpt2"),
):
    m = TargetLM(model)
    res = token_level_integrated_gradients(m, prompt)
    save_json(res, out)
    typer.echo(f"Saved attributions -> {out}")

@app.command()
def patch(
    source: str = typer.Option(...),
    target: str = typer.Option(...),
    layer: int = typer.Option(1),
    position: int = typer.Option(-1),
    out: Path = typer.Option(".artifacts/run1/patch.json"),
    model: str = typer.Option("sshleifer/tiny-gpt2"),
):
    m = TargetLM(model)
    res = run_basic_patch(m, source=source, tgt=target, layer=layer, position=position)
    save_json(res, out)
    typer.echo(f"Saved patch -> {out}")

@app.command()
def api(host: str = "0.0.0.0", port: int = 8000):
    import uvicorn
    uvicorn.run("llm_interpretor.api.server:app", host=host, port=port, reload=False)

@app.command()
def ui():
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "streamlit", "run", "ui/streamlit_app.py"], check=True)

if __name__ == "__main__":
    app()
