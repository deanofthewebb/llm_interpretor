# llm_interpretor

LLM-assisted interpretability pipeline implementing:
- **Instrumentation** (activations/attentions capture)
- **LLM-driven labeling** of neurons/features
- **Sparse Autoencoders** (SAE) for feature discovery
- **Attribution** (Integrated Gradients over embeddings)
- **Probing** (logistic regression)
- **Concept Vectors (TCAV-lite)**
- **Activation patching** (causal tests)
- **Validation & reporting**
- **UI & API** for visualization and deployment

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install -e .[dev]

# Ingest activations from tiny GPT-2 on sample texts
llm-interpretor ingest --texts data/samples.txt --out .artifacts/run1

# Train a sparse autoencoder on captured activations
llm-interpretor sae-train --acts .artifacts/run1/activations.parquet --out .artifacts/run1/sae

# (Optional) LLM-driven labeling of top-K neurons/features
# export LITELLM_MODEL=openai/gpt-4o-mini
# export OPENAI_API_KEY=sk-...
llm-interpretor label --acts .artifacts/run1/activations.parquet --topk 50 --out .artifacts/run1/labels.jsonl

# Integrated Gradients on a prompt
llm-interpretor attributions --prompt "I disliked the movie: too slow, predictable." --out .artifacts/run1/attrs.json

# Causal: residual patching demo
llm-interpretor patch --source "Paris is the capital of France."   --target "Berlin is the capital of Germany."   --layer 2 --position -2 --out .artifacts/run1/patch.json

# UI and API
llm-interpretor api --host 0.0.0.0 --port 8000
llm-interpretor ui
```

## Docker

```bash
cp .env.example .env
docker compose -f docker/docker-compose.yml up --build
```

## Notes

- Default target model: `sshleifer/tiny-gpt2` (fast, no keys).
- LLM labeling uses `litellm` with your provider (OpenAI, Anthropic, Azure, etc.).
- Integrated Gradients is implemented over **embeddings** (not token IDs).

## License

Apache-2.0 (adjust as needed)
