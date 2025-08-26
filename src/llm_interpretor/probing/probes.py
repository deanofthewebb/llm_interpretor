from __future__ import annotations
from typing import List, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from ..models.target import TargetLM

def build_probe_dataset(model: TargetLM, texts_pos: List[str], texts_neg: List[str], layer: int = -1):
    X = []
    y = []
    for t in texts_pos:
        X.append(model.embed(t, layer=layer).cpu().numpy()); y.append(1)
    for t in texts_neg:
        X.append(model.embed(t, layer=layer).cpu().numpy()); y.append(0)
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    return X, y

def train_probe(X: np.ndarray, y: np.ndarray) -> Tuple[LogisticRegression, float]:
    n = len(X)
    idx = np.arange(n)
    np.random.shuffle(idx)
    split = int(n*0.8) if n >= 5 else max(n-1, 1)
    tr, te = idx[:split], idx[split:]
    clf = LogisticRegression(max_iter=200).fit(X[tr], y[tr])
    acc = accuracy_score(y[te], clf.predict(X[te])) if len(te)>0 else float('nan')
    return clf, acc
