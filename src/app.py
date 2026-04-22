import os
import sys
import tempfile
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sentence_transformers import SentenceTransformer

sys.path.insert(0, os.path.dirname(__file__))
from detection import (
    get_connection, search_similar, compare_documents,
    get_all_similar_pairs, list_documents, delete_document, get_label
)
from indexing import index_document, read_file
from config import EMBEDDING_MODEL, THRESHOLD_DUPLICATE, THRESHOLD_VERY_SIMILAR, THRESHOLD_SIMILAR

st.set_page_config(page_title="DocSim", page_icon="🔍", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');
html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
.stApp { background: #0f1117; }
h1, h2, h3 { color: #f0f0f0 !important; }
.badge-dup  { background:#ef444422; color:#ef4444; border:1px solid #ef4444; border-radius:4px; padding:2px 10px; font-size:12px; font-weight:600; font-family:monospace; }
.badge-vs   { background:#f9731622; color:#f97316; border:1px solid #f97316; border-radius:4px; padding:2px 10px; font-size:12px; font-weight:600; font-family:monospace; }
.badge-sim  { background:#eab30822; color:#eab308; border:1px solid #eab308; border-radius:4px; padding:2px 10px; font-size:12px; font-weight:600; font-family:monospace; }
.badge-dif  { background:#22c55e22; color:#22c55e; border:1px solid #22c55e; border-radius:4px; padding:2px 10px; font-size:12px; font-weight:600; font-family:monospace; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return SentenceTransformer(EMBEDDING_MODEL)

@st.cache_resource
def load_conn():
    return get_connection()

def badge(label):
    l = label.upper()
    if "DUPLICATE" in l:   return '<span class="badge-dup">DUPLICATE</span>'
    if "VERY" in l:        return '<span class="badge-vs">VERY SIMILAR</span>'
    if "SIMILAR" in l:     return '<span class="badge-sim">SIMILAR</span>'
    return '<span class="badge-dif">DIFFERENT</span>'

def score_color(sim):
    if sim >= THRESHOLD_DUPLICATE:      return "#ef4444"
    if sim >= THRESHOLD_VERY_SIMILAR:   return "#f97316"
    if sim >= THRESHOLD_SIMILAR:        return "#eab308"
    return "#22c55e"

with st.sidebar:
    st.markdown("## 🔍 DocSim")
    st.markdown("**Oracle AI Vector Search**")
    st.markdown("---")
    page = st.radio("", [
        "📁 Documents",
        "⬆️ Upload",
        "🔎 Search Similar",
        "⚖️ Compare Two",
        "🕸️ Similarity Map"
    ], label_visibility="collapsed")
    st.markdown("---")
    st.markdown("**Thresholds**")
    st.markdown(f"🔴 Duplicate ≥ {int(THRESHOLD_DUPLICATE*100)}%")
    st.markdown(f"🟠 Very Similar ≥ {int(THRESHOLD_VERY_SIMILAR*100)}%")
    st.markdown(f"🟡 Similar ≥ {int(THRESHOLD_SIMILAR*100)}%")
    st.markdown(f"🟢 Different < {int(THRESHOLD_SIMILAR*100)}%")
    st.markdown("---")
    st.caption("Topici Speciale în BDTS · Tema 6")

# ── PAGE 1: Documents ──
if page == "📁 Documents":
    st.title("📁 Indexed Documents")
    try:
        conn = load_conn()
        docs = list_documents(conn)
        pairs = get_all_similar_pairs(conn, min_threshold=THRESHOLD_SIMILAR)
        duplicates = [p for p in pairs if p["similarity"] >= THRESHOLD_DUPLICATE]

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Documents", len(docs))
        c2.metric("Similar Pairs", len(pairs))
        c3.metric("Duplicates Found", len(duplicates))
        st.divider()

        if docs:
            for doc in docs:
                c1, c2 = st.columns([6, 1])
                with c1:
                    st.markdown(f"📄 **{doc['filename']}** — {doc['chunks']} chunk(s)")
                with c2:
                    if st.button("Delete", key=f"del_{doc['filename']}"):
                        delete_document(doc["filename"], conn)
                        st.rerun()
                st.divider()
        else:
            st.info("No documents indexed yet. Go to ⬆️ Upload.")
    except Exception as e:
        st.error(f"Oracle connection error: {e}")

# ── PAGE 2: Upload ──
elif page == "⬆️ Upload":
    st.title("⬆️ Upload Document")
    uploaded = st.file_uploader("Choose a PDF or TXT file", type=["pdf", "txt", "md"])
    if uploaded:
        st.success(f"Selected: **{uploaded.name}**")
        if st.button("Index Document", type="primary"):
            with st.spinner("Generating embeddings and storing in Oracle..."):
                try:
                    model = load_model()
                    conn = load_conn()
                    suffix = os.path.splitext(uploaded.name)[1]
                    tmp_dir = tempfile.mkdtemp()
                    final_path = os.path.join(tmp_dir, uploaded.name)
                    with open(final_path, "wb") as f:
                        f.write(uploaded.getvalue())
                    index_document(final_path, model, conn)
                    st.success(f"✅ '{uploaded.name}' indexed successfully!")
                    st.balloons()
                except Exception as e:
                    st.error(f"Error: {e}")

# ── PAGE 3: Search Similar ──
elif page == "🔎 Search Similar":
    st.title("🔎 Search Similar Documents")
    mode = st.radio("Input mode", ["Free text", "Upload file"], horizontal=True)

    query_text = ""
    if mode == "Free text":
        query_text = st.text_area("Enter text to search", height=150)
    else:
        up = st.file_uploader("Upload query document", type=["pdf", "txt", "md"])
        if up:
            suffix = os.path.splitext(up.name)[1]
            tmp_dir = tempfile.mkdtemp()
            tmp_path = os.path.join(tmp_dir, up.name)
            with open(tmp_path, "wb") as f:
                f.write(up.getvalue())
            query_text = read_file(tmp_path)
            st.info(f"Extracted {len(query_text)} characters.")

    top_k = st.slider("Number of results", 3, 20, 10)

    if st.button("Search", type="primary") and query_text.strip():
        with st.spinner("Running vector search on Oracle..."):
            try:
                model = load_model()
                conn = load_conn()
                results = search_similar(query_text, model, conn, top_k=top_k)
                st.markdown(f"### Results ({len(results)})")
                for r in results:
                    sim = r["similarity"]
                    c1, c2, c3 = st.columns([4, 1, 2])
                    with c1:
                        st.markdown(f"**{r['filename']}** · chunk {r['chunk_index']}")
                        st.caption(str(r["preview"]) + "...")
                    with c2:
                        st.markdown(f"**{sim:.1%}**")
                    with c3:
                        st.markdown(badge(r["label"]), unsafe_allow_html=True)
                    st.progress(min(sim, 1.0))
                    st.divider()
            except Exception as e:
                st.error(f"Error: {e}")

# ── PAGE 4: Compare Two ──
elif page == "⚖️ Compare Two":
    st.title("⚖️ Compare Two Documents")
    try:
        conn = load_conn()
        docs = list_documents(conn)
        files = [d["filename"] for d in docs]

        if len(files) < 2:
            st.warning("You need at least 2 indexed documents.")
        else:
            c1, c2 = st.columns(2)
            with c1:
                doc1 = st.selectbox("Document 1", files, index=0)
            with c2:
                doc2 = st.selectbox("Document 2", files, index=1)

            if st.button("Compare", type="primary"):
                if doc1 == doc2:
                    st.warning("Please select two different documents.")
                else:
                    with st.spinner("Computing cosine similarity in Oracle..."):
                        result = compare_documents(doc1, doc2, conn)
                        sim = result["similarity"]

                    c1, c2, c3 = st.columns(3)
                    c1.metric("Document 1", doc1)
                    c2.metric("Document 2", doc2)
                    c3.metric("Similarity", f"{sim:.1%}")

                    fig = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=sim * 100,
                        number={"suffix": "%", "font": {"size": 40, "color": "#f0f0f0"}},
                        gauge={
                            "axis": {"range": [0, 100], "tickcolor": "#666"},
                            "bar": {"color": score_color(sim)},
                            "bgcolor": "#1a1f2e",
                            "bordercolor": "#333",
                            "steps": [
                                {"range": [0, THRESHOLD_SIMILAR*100], "color": "#1a2e1a"},
                                {"range": [THRESHOLD_SIMILAR*100, THRESHOLD_VERY_SIMILAR*100], "color": "#2e2a1a"},
                                {"range": [THRESHOLD_VERY_SIMILAR*100, THRESHOLD_DUPLICATE*100], "color": "#2e1f1a"},
                                {"range": [THRESHOLD_DUPLICATE*100, 100], "color": "#2e1a1a"},
                            ],
                        },
                        title={"text": "Cosine Similarity Score", "font": {"color": "#aaa"}}
                    ))
                    fig.update_layout(paper_bgcolor="#0f1117", font_color="#f0f0f0", height=350)
                    st.plotly_chart(fig, use_container_width=True)
                    st.markdown(f"**Verdict:** {badge(result['label'])}", unsafe_allow_html=True)
    except Exception as e:
        st.error(f"Error: {e}")

# ── PAGE 5: Similarity Map ──
elif page == "🕸️ Similarity Map":
    st.title("🕸️ Similarity Map")
    threshold = st.slider("Minimum similarity (%)", 30, 95, 50) / 100

    try:
        conn = load_conn()
        pairs = get_all_similar_pairs(conn, min_threshold=threshold)

        if not pairs:
            st.info("No pairs found. Try lowering the threshold.")
        else:
            df = pd.DataFrame(pairs)
            df["similarity_%"] = (df["similarity"] * 100).round(1)
            st.dataframe(df[["file1", "file2", "similarity_%", "label"]], use_container_width=True)

            docs = list_documents(conn)
            files = [d["filename"] for d in docs]

            if len(files) <= 15:
                import numpy as np
                n = len(files)
                mat = np.zeros((n, n))
                np.fill_diagonal(mat, 1.0)
                idx_map = {f: i for i, f in enumerate(files)}
                for p in pairs:
                    i = idx_map.get(p["file1"])
                    j = idx_map.get(p["file2"])
                    if i is not None and j is not None:
                        mat[i][j] = p["similarity"]
                        mat[j][i] = p["similarity"]

                short = [f[:25] + "..." if len(f) > 25 else f for f in files]
                fig = px.imshow(
                    mat, x=short, y=short,
                    color_continuous_scale=[[0,"#1a1f2e"],[0.6,"#1e40af"],[0.8,"#f97316"],[1,"#ef4444"]],
                    zmin=0, zmax=1, text_auto=".2f"
                )
                fig.update_layout(paper_bgcolor="#0f1117", font_color="#f0f0f0", height=500)
                st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.error(f"Error: {e}")
