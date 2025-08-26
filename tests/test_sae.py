import pandas as pd
from llm_interpretor.features.sae_train import train_sae

def test_sae_train(tmp_path):
    # tiny fake activations
    df = pd.DataFrame({
        "text": ["a","a","b","b"],
        "layer": [0,0,0,0],
        "token_idx": [0,1,0,1],
        "unit": [0,1,0,1],
        "activation": [1.0,0.1,0.2,0.9]
    })
    out_dir = tmp_path / "sae"
    train_sae(df, epochs=1, out_dir=out_dir)
    assert (out_dir / "sae.pt").exists()
