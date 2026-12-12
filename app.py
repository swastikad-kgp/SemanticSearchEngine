import sys
import time
from pathlib import Path
import altair as alt

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT / "src"))

from data_loader import load_dataset
from inverted_index import InvertedIndex
from tfidf import TFIDFSearch
from bm25 import BM25Search
from embedding_engine import EmbeddingEngine
from vector_index import VectorIndex
from hnsw_index import HNSWIndex
from hybrid_search import HybridSearch
from reranker import CrossEncoderReranker, RerankedSearch

st.set_page_config(
    page_title="Semantic Search Engine",
    page_icon="🔎",
    layout="wide"
)

@st.cache_resource
def load_resources():

    corpus, queries, qrels = load_dataset()

    inverted = InvertedIndex.load(
        ROOT / "indexes" / "inverted_index.json"
    )

    tfidf = TFIDFSearch(inverted)

    bm25 = BM25Search(inverted)

    vector = VectorIndex.load(
        ROOT / "indexes" / "dense"
    )

    hnsw = HNSWIndex.load(
        ROOT / "indexes" / "hnsw"
    )

    hnsw.set_ef_search(128)

    engine = EmbeddingEngine()

    hybrid = HybridSearch(
        bm25,
        hnsw,
        engine,
        candidate_k=100,
        rrf_k=60,
        lexical_weight=1.0,
        dense_weight=1.0
    )

    return {
        "corpus": corpus,
        "queries": queries,
        "tfidf": tfidf,
        "bm25": bm25,
        "vector": vector,
        "hnsw": hnsw,
        "engine": engine,
        "hybrid": hybrid
    }

@st.cache_resource
def load_reranker():

    return CrossEncoderReranker()

def execute_search(resources, query, method, top_k):

    if method == "TF-IDF":

        return resources["tfidf"].search(
            query, top_k=top_k
        )

    if method == "BM25":

        return resources["bm25"].search(
            query, top_k=top_k
        )

    if method == "Dense Exact":

        embedding = resources["engine"].encode_query(query)

        return resources["vector"].search(
            embedding, top_k=top_k
        )

    if method == "Dense HNSW":

        embedding = resources["engine"].encode_query(query)

        return resources["hnsw"].search(
            embedding, top_k=top_k
        )

    if method == "Hybrid RRF":

        return resources["hybrid"].search(
            query, top_k=top_k
        )

    if method == "Cross-Encoder Reranking":

        reranked = RerankedSearch(
            resources["hybrid"],
            load_reranker(),
            resources["corpus"],
            candidate_k=50
        )

        return reranked.search(
            query, top_k=top_k
        )

    raise ValueError("Unknown search method")

def search_page():

    st.title("Semantic Search Engine")

    st.caption(
        "Scientific document retrieval using lexical, "
        "semantic and hybrid ranking algorithms."
    )

    with st.spinner("Loading search engine..."):

        resources = load_resources()

    corpus = resources["corpus"]

    c1, c2, c3 = st.columns(3)

    c1.metric("Indexed documents", f"{len(corpus):,}")

    c2.metric("Search modes", 6)

    c3.metric("Embedding dimensions", 384)

    st.divider()

    with st.sidebar:

        st.header("Search configuration")

        method = st.selectbox(
            "Retrieval algorithm",
            [
                "TF-IDF",
                "BM25",
                "Dense Exact",
                "Dense HNSW",
                "Hybrid RRF",
                "Cross-Encoder Reranking"
            ],
            index=4
        )

        top_k = st.slider(
            "Number of results",
            min_value=1,
            max_value=20,
            value=10
        )

        st.divider()

        st.caption("Dataset: SciFact")

        st.caption(
            "Embedding model: all-MiniLM-L6-v2"
        )

        st.caption(
            "Device: " + str(resources["engine"].device)
        )

    with st.form("search_form"):

        query = st.text_input(
            "Search scientific literature",
            placeholder="Enter a question, topic or scientific claim..."
        )

        submitted = st.form_submit_button(
            "Search",
            type="primary",
            use_container_width=True
        )

    if submitted:

        if not query.strip():

            st.warning("Please enter a search query.")

            return

        with st.spinner("Searching documents..."):

            start = time.perf_counter()

            results = execute_search(
                resources,
                query,
                method,
                top_k
            )

            latency = (
                time.perf_counter() - start
            ) * 1000

        st.session_state["last_search"] = {
            "query": query,
            "method": method,
            "results": results,
            "latency": latency
        }

    if "last_search" not in st.session_state:

        st.info(
            "Try searching for brain development, "
            "immune response, or magnetic resonance imaging."
        )

        return

    last = st.session_state["last_search"]

    results = last["results"]

    st.subheader("Search results")

    st.caption(f'Query: {last["query"]}')

    c1, c2, c3 = st.columns(3)

    c1.metric("Results", len(results))

    c2.metric(
        "Search latency",
        f'{last["latency"]:.2f} ms'
    )

    c3.metric("Algorithm", last["method"])

    if not results:

        st.warning("No matching documents found.")

        return

    for rank, (docid, score) in enumerate(results, 1):

        document = corpus[docid]

        with st.container(border=True):

            st.subheader(
                f'{rank}. {document["title"]}'
            )

            st.caption(
                f"Document ID: {docid} | "
                f"Ranking score: {score:.6f}"
            )

            abstract = document["text"]

            if len(abstract) > 350:

                st.write(abstract[:350] + "...")

                with st.expander("Read full abstract"):

                    st.write(abstract)

            else:

                st.write(abstract)

def benchmark_page():

    st.title("Retrieval Benchmark Dashboard")

    st.caption(
        "Experimental evaluation on the SciFact dataset."
    )

    path = ROOT / "results" / "final_comparison.csv"

    if not path.exists():

        st.error("Benchmark results not found.")

        return

    results = pd.read_csv(path)

    st.subheader("Model comparison")

    st.dataframe(
        results.round(4),
        hide_index=True,
        use_container_width=True
    )

    best = results.loc[
        results["NDCG@10"].idxmax()
    ]

    fastest = results.loc[
        results["median_latency_ms"].idxmin()
    ]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Best NDCG@10",
        f'{best["NDCG@10"]:.4f}'
    )

    c2.metric(
        "Best ranking method",
        best["method"]
    )

    c3.metric(
        "Fastest median latency",
        f'{fastest["median_latency_ms"]:.2f} ms'
    )

    st.subheader("Ranking quality")



    st.caption(
        "Comparison of retrieval effectiveness across "
        "all evaluated ranking methods. Higher is better."
    )

    metric_columns = [
        "Recall@10",
        "MRR@10",
        "NDCG@10",
        "MAP@10"
    ]

    quality_data = results.melt(
        id_vars="method",
        value_vars=metric_columns,
        var_name="Metric",
        value_name="Score"
    )

    quality_chart = (
        alt.Chart(quality_data)
        .mark_bar(
            cornerRadiusTopLeft=3,
            cornerRadiusTopRight=3
        )
        .encode(
            x=alt.X(
                "method:N",
                title=None,
                sort=results["method"].tolist(),
                axis=alt.Axis(labelAngle=-25)
            ),
            xOffset=alt.XOffset(
                "Metric:N",
                sort=metric_columns
            ),
            y=alt.Y(
                "Score:Q",
                title="Evaluation score",
                scale=alt.Scale(domain=[0, 1])
            ),
            color=alt.Color(
                "Metric:N",
                scale=alt.Scale(
                    domain=metric_columns,
                    range=[
                        "#818CF8",
                        "#38BDF8",
                        "#34D399",
                        "#FBBF24"
                    ]
                ),
                legend=alt.Legend(
                    orient="top",
                    title=None
                )
            ),
            tooltip=[
                alt.Tooltip("method:N", title="Method"),
                alt.Tooltip("Metric:N"),
                alt.Tooltip("Score:Q", format=".4f")
            ]
        )
        .properties(height=380)
        .configure_view(stroke=None)
    )

    st.altair_chart(quality_chart, width="stretch")

    

    st.subheader("Search latency")

    st.caption(
        "Median query latency in milliseconds. "
        "Lower is better."
    )

    latency_data = results.copy()

    latency_data["Stage"] = latency_data["method"].map(
        lambda name: (
            "Cross-encoder reranking"
            if name.startswith("Reranker")
            else "Hybrid retrieval"
            if name == "Hybrid RRF"
            else "First-stage retrieval"
        )
    )

    latency_chart = alt.Chart(latency_data).encode(
        y=alt.Y(
            "method:N",
            title=None,
            sort=results["method"].tolist()
        ),
        x=alt.X(
            "median_latency_ms:Q",
            title="Median latency (ms)",
            scale=alt.Scale(domain=[0, 550])
        )
    )

    bars = latency_chart.mark_bar(
        cornerRadiusEnd=4,
        size=26
    ).encode(
        color=alt.Color(
            "Stage:N",
            scale=alt.Scale(
                domain=[
                    "First-stage retrieval",
                    "Hybrid retrieval",
                    "Cross-encoder reranking"
                ],
                range=[
                    "#38BDF8",
                    "#34D399",
                    "#818CF8"
                ]
            ),
            legend=alt.Legend(
                orient="top",
                title=None
            )
        ),
        tooltip=[
            alt.Tooltip("method:N", title="Method"),
            alt.Tooltip(
                "median_latency_ms:Q",
                title="Latency (ms)",
                format=".2f"
            )
        ]
    )

    labels = latency_chart.mark_text(
        align="left",
        dx=7,
        fontSize=12,
        color="#E2E8F0"
    ).encode(
        text=alt.Text(
            "median_latency_ms:Q",
            format=".2f"
        )
    )

    st.altair_chart(
        (bars + labels)
        .properties(height=340)
        .configure_view(stroke=None),
        width="stretch"
    )

    st.subheader("Experimental analysis")

    plots = {
        "Lexical retrieval": "lexical_quality.png",
        "Dense retrieval": "dense_quality_comparison.png",
        "Hybrid retrieval": "hybrid_quality.png",
        "Cross-encoder reranking": "reranker_quality.png",
        "Quality-latency trade-off": "reranker_tradeoff.png"
    }

    selected = st.selectbox(
        "Select experiment",
        list(plots)
    )

    image_path = ROOT / "results" / plots[selected]

    if image_path.exists():

        st.image(
            str(image_path),
            use_container_width=True
        )

    st.caption(
        "Results are based on 300 SciFact test queries. "
        "Latency depends on hardware and runtime conditions. "
        "Configurations have not been independently tuned "
        "on a separate validation set."
    )

def about_page():

    st.title("About the Search Engine")

    st.markdown("""
    ### Project overview

    A scientific document retrieval system combining
    traditional information retrieval algorithms,
    transformer embeddings, approximate nearest-neighbor
    search and neural reranking.

    ### Retrieval architecture

    1. Document preprocessing and tokenization
    2. Inverted index construction
    3. TF-IDF and BM25 ranking
    4. Transformer-based document embeddings
    5. Exact and HNSW vector retrieval
    6. Reciprocal Rank Fusion
    7. Cross-encoder reranking

    ### Evaluation

    - Precision
    - Recall
    - Mean Reciprocal Rank
    - Normalized Discounted Cumulative Gain
    - Mean Average Precision
    - Search latency
    - Approximate neighbor recall

    ### Technologies

    Python, NumPy, PyTorch, Sentence Transformers,
    FAISS, Pandas, Matplotlib and Streamlit.

    ### Author

    **Swastika Dash**

    Indian Institute of Technology Kharagpur
    """)

search_tab, benchmark_tab, about_tab = st.tabs(
    [
        "Search",
        "Benchmarks",
        "About"
    ]
)

with search_tab:

    search_page()

with benchmark_tab:

    benchmark_page()

with about_tab:

    about_page()