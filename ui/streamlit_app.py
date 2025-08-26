import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="LLM Interpretability", layout="wide")

st.title("LLM-Assisted Interpretability")
st.sidebar.header("Artifacts")
workdir = Path(st.sidebar.text_input("Artifacts directory", ".artifacts/run1")).expanduser()

tab1, tab2, tab3, tab4 = st.tabs(["Activations", "SAE Atlas", "Attributions", "Patching"])

with tab1:
    st.subheader("Top Activations per (Layer, Unit)")
    acts_path = workdir / "activations.parquet"
    if acts_path.exists():
        df = pd.read_parquet(acts_path)
        layer = st.selectbox("Layer", sorted(df["layer"].unique()))
        unit = st.number_input("Unit", min_value=0, value=0, step=1)
        topk = st.slider("Top-K", 5, 200, 50)
        q = df[(df["layer"] == layer) & (df["unit"] == unit)].sort_values("activation", ascending=False).head(topk)
        st.dataframe(q[["text","token_idx","activation"]], use_container_width=True)
        fig = px.histogram(q, x="activation", nbins=30, title="Activation distribution")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(f"Missing {acts_path}")

with tab2:
    st.subheader("Sparse Autoencoder Feature Atlas")
    atlas_path = workdir / "sae" / "feature_atlas.parquet"
    if atlas_path.exists():
        atlas = pd.read_parquet(atlas_path)
        feat = st.selectbox("Feature", sorted(atlas["feature"].unique()))
        view = atlas[atlas["feature"] == feat].sort_values("activation", ascending=False).head(30)
        st.dataframe(view[["text","layer","token_idx","activation"]], use_container_width=True)
        fig = px.bar(view, x="activation", y="text", orientation="h", title="Top texts for feature")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(f"Missing {atlas_path}")

with tab3:
    st.subheader("Integrated Gradients")
    attrs_path = workdir / "attrs.json"
    if attrs_path.exists():
        payload = json.loads(attrs_path.read_text(encoding="utf-8"))
        df = pd.DataFrame({"token": payload["tokens"], "attr": payload["attr"]})
        st.dataframe(df, use_container_width=True)
        fig = px.bar(df, x="token", y="attr", title="Token attributions (IG)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Convergence delta: {payload.get('delta'):.4f}")
    else:
        st.info(f"Missing {attrs_path}")

with tab4:
    st.subheader("Activation Patching Result")
    pj = workdir / "patch.json"
    if pj.exists():
        p = json.loads(pj.read_text(encoding="utf-8"))
        st.json(p)
        tgt = pd.DataFrame(p["top_tokens_target"], columns=["token","p_target"])
        pat = pd.DataFrame(p["top_tokens_patched"], columns=["token","p_patched"])
        fig = px.bar(tgt.merge(pat, on="token", how="outer").fillna(0), x="token", y=["p_target", "p_patched"], barmode="group", title="Top tokens: target vs patched")
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Layer {p['layer']} Pos {p['position']} — KL divergence: {p['kl_div']:.6f}")
    else:
        st.info(f"Missing {pj}")
