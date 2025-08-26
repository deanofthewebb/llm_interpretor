from pathlib import Path
import pandas as pd
from ..utils.io import save_parquet, load_parquet

class FeatureStore:
    def __init__(self, root: str | Path):
        self.root = Path(root); self.root.mkdir(parents=True, exist_ok=True)

    def write_activations(self, df: pd.DataFrame, name="activations.parquet"):
        save_parquet(df, self.root / name)

    def read_activations(self, name="activations.parquet") -> pd.DataFrame:
        return load_parquet(self.root / name)
