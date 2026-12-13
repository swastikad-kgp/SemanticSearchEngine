
# SemanticSearchEngine

### Hybrid Information Retrieval with Transformer Embeddings, HNSW and Neural Reranking

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-146_Passing-brightgreen)
![Dataset](https://img.shields.io/badge/Dataset-SciFact-purple)

[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://semantic-search-swastika.streamlit.app)

**Live Demo:** [Try the Semantic Search Engine](https://semantic-search-swastika.streamlit.app)

Explore 5,183 scientific documents using six retrieval modes, compare ranking algorithms, and view experimental benchmark results directly in your browser.

> **Deployment note:** The application is hosted on Streamlit Community Cloud. Precomputed indexes reduce cold-start computation. Initial loading and cross-encoder reranking may take longer due to shared CPU resource limits.



A scientific document search engine combining classical lexical retrieval, transformer-based semantic search, approximate nearest-neighbor indexing, reciprocal rank fusion and cross-encoder reranking.

Built and evaluated on the SciFact benchmark, the project compares different retrieval architectures in terms of ranking effectiveness and query latency. It includes custom lexical indexing and ranking implementations, a modular vector retrieval pipeline, an evaluation framework and an interactive Streamlit application.

## Highlights

| Metric | Result |
|---|---:|
| Indexed scientific documents | 5,183 |
| Evaluation queries | 300 |
| Interactive retrieval modes | 6 |
| Final benchmark configurations | 7 |
| Embedding dimensions | 384 |
| Automated tests | 146 passing |
| Best observed NDCG@10 | 0.6944 |
| Best observed Recall@10 | 82.72% |
| Lowest observed median query latency | 4.83 ms |

## Contents

- [Application](#application)
- [System Architecture](#system-architecture)
- [Retrieval Methods](#retrieval-methods)
- [Dataset](#dataset)
- [Evaluation Methodology](#evaluation-methodology)
- [Experimental Results](#experimental-results)
- [Project Structure](#project-structure)
- [Installation and Setup](#installation-and-setup)
- [Reproducing the Experiments](#reproducing-the-experiments)
- [Automated Testing](#automated-testing)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [References](#references)

---

## Application

The Streamlit application provides an interface for searching scientific literature, comparing retrieval methods and inspecting benchmark results.

Users can select a retrieval method, configure the number of returned documents, inspect document abstracts and view query execution latency.

### Search Interface

![Search homepage](docs/screenshots/homepage.png)

### Search Results

![Search results](docs/screenshots/search_results.png)

### Benchmark Dashboard

![Benchmark dashboard](docs/screenshots/benchmark_dashboard.png)

### Retrieval Quality and Latency

![Benchmark charts](docs/screenshots/benchmark_charts.png)

---

## System Architecture

The system separates offline document indexing from online query retrieval. Document representations and search indexes are constructed in advance and reused during search.

### Offline Index Construction

```mermaid
flowchart TD
    A[SciFact Corpus] --> B[Text Tokenization]
    A --> C[MiniLM Embedding Model]

    B --> D[Document Term Statistics]
    D --> E[Inverted Index]

    C --> F[384-Dimensional Embeddings]
    F --> G[Exact Vector Index]
    F --> H[FAISS HNSW Index]

    E --> I[Persisted Lexical Index]
    G --> J[Persisted Dense Index]
    H --> K[Persisted HNSW Index]
```

### Online Query Retrieval

```mermaid
flowchart TD
    Q[User Query] --> A[Lexical Query Processing]
    Q --> B[Query Embedding]

    A --> C[TF-IDF]
    A --> D[BM25]

    B --> E[Exact Vector Search]
    B --> F[HNSW Search]

    D --> G[Reciprocal Rank Fusion]
    F --> G

    G --> H[Hybrid Ranked Candidates]
    H --> I[Optional Cross-Encoder Reranking]

    C --> J[Ranked Search Results]
    D --> J
    E --> J
    F --> J
    H --> J
    I --> J

    J --> K[Streamlit Application]
```

Each retrieval component can be evaluated independently or combined into a multi-stage retrieval pipeline.

---

## Retrieval Methods

### 1. Inverted Index

The lexical retrieval pipeline uses a custom inverted index that maps terms to the documents in which they occur.

Document term frequencies and corpus-level statistics are maintained for lexical scoring. This allows retrieval to access relevant postings rather than scanning the complete document collection for every query.

The index can be serialized and loaded from disk, avoiding repeated construction during application startup.

### 2. TF-IDF

TF-IDF provides the initial lexical retrieval baseline.

Term frequency measures the occurrence of a term within a document, while inverse document frequency reduces the influence of terms that appear frequently throughout the corpus.

The method is computationally inexpensive and provides a useful baseline for comparing more complex retrieval architectures.

### 3. BM25

BM25 improves upon basic term-frequency scoring through frequency saturation and document-length normalization.

The standard BM25 scoring function is:

$$
\mathrm{BM25}(q,d)=
\sum_{t\in q}
\mathrm{IDF}(t)
\frac{f(t,d)(k_1+1)}
{f(t,d)+k_1(1-b+b|d|/\mathrm{avgdl})}
$$

Where:

- $f(t,d)$ is the frequency of term $t$ in document $d$.
- $|d|$ is the document length.
- $\mathrm{avgdl}$ is the average document length.
- $k_1$ controls term-frequency saturation.
- $b$ controls document-length normalization.

BM25 is implemented as a separate retrieval module and serves as the lexical component of the hybrid search pipeline.

### 4. Dense Semantic Retrieval

The dense retrieval pipeline uses the pretrained `sentence-transformers/all-MiniLM-L6-v2` model to represent documents and queries as 384-dimensional vectors.

Unlike lexical retrieval, dense retrieval can identify semantically related documents even when the query and document do not share identical keywords.

Cosine similarity between two vectors is defined as:

$$
\mathrm{sim}(q,d)=
\frac{q\cdot d}{\|q\|\|d\|}
$$

For L2-normalized vectors, cosine similarity is equivalent to their dot product.

The project includes both exact vector retrieval and approximate vector retrieval, allowing their performance to be compared independently.

Document embeddings are generated offline and stored for subsequent searches.

### 5. HNSW Approximate Nearest-Neighbor Search

Hierarchical Navigable Small World graphs provide an approximate alternative to exhaustive vector similarity search.

HNSW organizes vectors into a multi-layer proximity graph. During retrieval, graph traversal is used to locate promising candidates without requiring an exhaustive comparison against every indexed vector.

The project uses FAISS for HNSW construction, persistence and approximate nearest-neighbor retrieval.

The HNSW experiments examine:

- Approximate neighbor recall relative to exact search.
- Query latency.
- Relevance-based retrieval effectiveness.
- Index storage requirements.
- The effect of search exploration depth.

The final hybrid retrieval configuration uses an HNSW search exploration parameter of `efSearch = 128`.

### 6. Hybrid Retrieval

Lexical and semantic retrieval capture different aspects of relevance.

BM25 is effective at identifying informative keyword matches, while dense retrieval captures semantic relationships between queries and documents.

The hybrid pipeline combines both ranked result lists using Reciprocal Rank Fusion (RRF):

$$
\mathrm{RRF}(d)=
\sum_{i=1}^{m}
\frac{w_i}{k+r_i(d)}
$$

Where:

- $r_i(d)$ is the rank of document $d$ in retrieval system $i$.
- $w_i$ is the weight assigned to retrieval system $i$.
- $k$ is the rank-smoothing constant.

Only retrieval lists containing the document contribute to its fusion score.

RRF combines rankings rather than raw relevance scores, avoiding the need to directly compare BM25 scores with dense similarity scores.

The final hybrid configuration uses:

| Parameter | Value |
|---|---:|
| Lexical retrieval method | BM25 |
| Dense retrieval method | MiniLM HNSW |
| RRF constant | 60 |
| Lexical weight | 1.0 |
| Dense weight | 1.0 |
| HNSW efSearch | 128 |

### 7. Cross-Encoder Reranking

A cross-encoder jointly processes a query and a candidate document to produce a relevance score.

Unlike a bi-encoder, which generates independent query and document representations, a cross-encoder allows direct interaction between their tokens.

This generally requires more computation, making exhaustive cross-encoder scoring impractical for efficient retrieval.

The reranking pipeline therefore operates on a limited set of candidates produced by hybrid retrieval.

```mermaid
flowchart LR
    A[Query] --> B[Hybrid Retrieval]
    B --> C[Top N Candidates]
    C --> D[Cross-Encoder Scoring]
    D --> E[Reordered Candidates]
    E --> F[Top 10 Results]
```

Candidate depths of 20, 50 and 100 are evaluated to examine how the number of reranked documents affects retrieval quality and latency.

The pretrained neural models are used for inference without task-specific fine-tuning.

---

## Dataset

The project uses the BEIR-formatted version of SciFact.

SciFact provides scientific claims, a corpus of research abstracts and annotations linking claims to relevant documents. In this project, the claims are treated as search queries and the abstracts form the searchable document collection.

| Dataset characteristic | Value |
|---|---:|
| Document corpus | 5,183 documents |
| Evaluation split | Test |
| Evaluation queries | 300 |
| Document domain | Scientific literature |

The dataset download script retrieves the SciFact archive and verifies its MD5 checksum before extraction.

Raw dataset files and generated search indexes are excluded from version control and can be constructed locally.

Resources:

- [SciFact](https://github.com/allenai/scifact)
- [BEIR Benchmark](https://github.com/beir-cellar/beir)
- [SciFact Dataset Archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip)

---

## Evaluation Methodology

Retrieval methods are evaluated against relevance judgments from the SciFact test split.

The primary comparison uses the top 10 retrieved documents for each of the 300 evaluation queries.

### Ranking Metrics

| Metric | Description |
|---|---|
| Precision@K | Proportion of the top K positions containing relevant documents |
| Recall@K | Proportion of known relevant documents retrieved within the top K |
| MRR@K | Mean reciprocal rank of the first relevant result |
| NDCG@K | Ranking quality accounting for relevance and document position |
| MAP@K | Mean average precision truncated at rank K |
| Median latency | Median measured query execution time |
| Approximate neighbor recall | Agreement between approximate and exact vector neighbors |

The evaluation metrics are implemented in a dedicated Python module, allowing the same evaluation framework to be used across retrieval methods.

### Normalized Discounted Cumulative Gain

NDCG is one of the primary metrics used in the final comparison because it rewards relevant documents appearing near the top of the ranked results.

The standard discounted cumulative gain formulation is:

$$
\mathrm{DCG}@K=
\sum_{i=1}^{K}
\frac{2^{rel_i}-1}{\log_2(i+1)}
$$

The score is normalized against the ideal ranking:

$$
\mathrm{NDCG}@K=
\frac{\mathrm{DCG}@K}
{\mathrm{IDCG}@K}
$$

Ranking metrics are reported alongside latency because improvements in retrieval quality can require additional computation.

---

## Experimental Results

### Final Retrieval Comparison

Results obtained on 300 SciFact test queries:

| Retrieval Method | Recall@10 | MRR@10 | NDCG@10 | MAP@10 | Median Latency |
|---|---:|---:|---:|---:|---:|
| TF-IDF | 0.7785 | 0.5937 | 0.6327 | 0.5794 | **4.83 ms** |
| BM25 | 0.7849 | 0.6328 | 0.6647 | 0.6204 | 6.58 ms |
| MiniLM HNSW | 0.7833 | 0.6047 | 0.6451 | 0.5959 | 6.74 ms |
| Hybrid RRF | 0.8179 | 0.6485 | 0.6866 | 0.6392 | 16.42 ms |
| Reranker-20 | 0.8211 | **0.6618** | 0.6926 | 0.6453 | 120.16 ms |
| Reranker-50 | **0.8272** | 0.6615 | **0.6944** | **0.6461** | 246.34 ms |
| Reranker-100 | 0.8156 | 0.6582 | 0.6895 | 0.6433 | 473.32 ms |

Bold values indicate the best observed result for each metric among the listed configurations.

The complete comparison is available in [final_comparison.csv](results/final_comparison.csv).

Latency measurements describe the local experimental environment and are not hardware-independent performance guarantees.

### Ranking Effectiveness

![Retrieval quality comparison](results/reranker_quality.png)

### Query Latency

![Latency comparison](results/reranker_latency.png)

### Quality-Latency Trade-off

![Quality latency tradeoff](results/reranker_tradeoff.png)

### Key Findings

#### Hybrid retrieval improves upon individual retrieval methods

Hybrid RRF achieves an NDCG@10 of 0.6866, compared with 0.6647 for BM25 and 0.6451 for MiniLM HNSW.

This corresponds to approximately:

- 3.29% relative improvement over BM25.
- 6.43% relative improvement over MiniLM HNSW.

Hybrid retrieval also improves Recall@10 from 0.7849 for BM25 to 0.8179.

These results suggest that lexical and semantic retrieval provide complementary relevance signals on SciFact.

#### Neural reranking improves ranking quality at additional computational cost

Reranking 50 candidates produces the highest observed Recall@10, NDCG@10 and MAP@10.

Compared with TF-IDF, Reranker-50 achieves:

- Approximately 9.75% higher relative NDCG@10.
- A 4.87 percentage-point improvement in Recall@10.

However, its median query latency increases to 246.34 ms.

Reranker-20 achieves the highest observed MRR@10 while requiring less than half the median latency of Reranker-50.

#### Hybrid retrieval offers a favorable quality-latency trade-off

Hybrid RRF achieves approximately 98.88% of the NDCG@10 score obtained by Reranker-50, with approximately one-fifteenth of its median query latency.

| Configuration | NDCG@10 | Median Latency |
|---|---:|---:|
| Hybrid RRF | 0.6866 | 16.42 ms |
| Reranker-50 | 0.6944 | 246.34 ms |

The additional ranking improvement from neural reranking is relatively small compared with the increase in computation.

This makes hybrid retrieval an attractive configuration when query latency is an important constraint.

#### Increasing reranking depth does not guarantee better results

Increasing candidate depth from 50 to 100 nearly doubles median latency without improving any of the four reported ranking metrics.

Among the tested candidate depths, 50 produces the highest observed NDCG@10, Recall@10 and MAP@10.

These observations are specific to the evaluated dataset and configurations.

### Approximate Vector Search Analysis

HNSW is evaluated separately against exact vector retrieval to examine how approximate search affects neighbor recall, latency and relevance-based ranking quality.

![HNSW speed and accuracy](results/hnsw_speed_accuracy.png)

Approximate neighbor recall and relevance-based recall measure different properties. Reproducing exact vector neighbors does not necessarily guarantee that the retrieved documents are more relevant to the query.

Additional HNSW results:

- [Neighbor recall](results/hnsw_neighbor_recall.png)
- [Query latency](results/hnsw_latency.png)
- [Relevance-based ranking quality](results/hnsw_relevance_quality.png)
- [Index storage comparison](results/hnsw_storage.csv)
- [Benchmark summary](results/hnsw_summary.csv)

### Additional Experiments

The project includes separate benchmarks for lexical, dense, approximate, hybrid and reranked retrieval.

| Experiment | Results | Visualization |
|---|---|---|
| Lexical retrieval | [CSV](results/lexical_summary.csv) | [Ranking quality](results/lexical_quality.png) |
| Dense retrieval | [CSV](results/dense_summary.csv) | [Ranking quality](results/dense_quality_comparison.png) |
| HNSW retrieval | [CSV](results/hnsw_summary.csv) | [Speed-accuracy trade-off](results/hnsw_speed_accuracy.png) |
| Hybrid retrieval | [CSV](results/hybrid_summary.csv) | [Ranking quality](results/hybrid_quality.png) |
| Neural reranking | [CSV](results/reranker_summary.csv) | [Quality-latency trade-off](results/reranker_tradeoff.png) |

The [results directory](results/) contains aggregate benchmark summaries, per-query results and additional experimental visualizations.

---

## Technology Stack

| Technology | Application |
|---|---|
| Python | Core implementation |
| NumPy | Numerical operations and exact vector retrieval |
| PyTorch | Pretrained neural model inference |
| Sentence Transformers | Bi-encoder embeddings and cross-encoder inference |
| FAISS | HNSW indexing and approximate vector retrieval |
| Pandas | Experimental data processing |
| Matplotlib | Benchmark visualizations |
| Altair | Interactive charts |
| Streamlit | Search application and benchmark dashboard |
| unittest | Automated testing |

---

## Project Structure

```text
SemanticSearchEngine/
├── src/
│   ├── download_data.py
│   ├── data_loader.py
│   ├── tokenizer.py
│   ├── inverted_index.py
│   ├── tfidf.py
│   ├── bm25.py
│   ├── embedding_engine.py
│   ├── vector_index.py
│   ├── hnsw_index.py
│   ├── hybrid_search.py
│   ├── reranker.py
│   ├── metrics.py
│   ├── benchmark_lexical.py
│   ├── benchmark_dense.py
│   ├── benchmark_hnsw.py
│   ├── benchmark_hybrid.py
│   └── benchmark_reranker.py
├── tests/
│   ├── test_tokenizer.py
│   ├── test_inverted_index.py
│   ├── test_lexical_search.py
│   ├── test_vector_index.py
│   ├── test_hnsw_index.py
│   ├── test_hybrid_search.py
│   ├── test_reranker.py
│   └── test_metrics.py
├── results/
├── docs/
│   └── screenshots/
│       ├── homepage.png
│       ├── search_results.png
│       ├── benchmark_dashboard.png
│       └── benchmark_charts.png
├── .streamlit/
│   └── config.toml
├── app.py
├── requirements.txt
├── requirements-full.txt
├── .gitignore
└── README.md
```

### Component Overview

| Component | Responsibility |
|---|---|
| `data_loader.py` | Dataset and relevance judgment loading |
| `tokenizer.py` | Text preprocessing and tokenization |
| `inverted_index.py` | Lexical indexing and persistence |
| `tfidf.py` | TF-IDF retrieval |
| `bm25.py` | BM25 retrieval |
| `embedding_engine.py` | Transformer-based embedding generation |
| `vector_index.py` | Exact vector retrieval and persistence |
| `hnsw_index.py` | FAISS HNSW indexing and retrieval |
| `hybrid_search.py` | Lexical-dense rank fusion |
| `reranker.py` | Cross-encoder reranking pipeline |
| `metrics.py` | Information retrieval evaluation metrics |
| `benchmark_*.py` | Experimental evaluation and visualization |
| `app.py` | Interactive search and benchmark application |
| `tests/` | Automated tests |
| `results/` | Benchmark reports and visualizations |

The `data/` and `indexes/` directories are generated locally during setup and are excluded from version control.

---

## Installation and Setup

The project was developed and tested using Python 3.12.10 on Windows.

An internet connection is required for the initial dataset and pretrained model downloads.

### 1. Obtain the Repository

Clone or download the repository and open a terminal in the `SemanticSearchEngine` directory.

### 2. Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
python -m venv .venv
source .venv/bin/activate
```

The Linux and macOS commands are provided for reference; the complete project has been tested on Windows.

### 3. Install Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install PyTorch using the appropriate CPU or CUDA configuration for your system:

https://pytorch.org/get-started/locally/

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

Check dependency consistency:

```bash
python -m pip check
```

`requirements.txt` contains the pinned direct project dependencies.

`requirements-full.txt` records the original development environment and may contain platform-specific dependencies.

### 4. Download the Dataset

```bash
python src/download_data.py
```

The download script verifies the dataset archive and prepares the following directory structure:

```text
data/
└── scifact/
    ├── corpus.jsonl
    ├── queries.jsonl
    └── qrels/
        ├── train.tsv
        └── test.tsv
```

### 5. Build the Search Indexes

Run the following scripts in order:

```bash
python src/inverted_index.py
python src/vector_index.py
python src/hnsw_index.py
```

The dense vector index must be constructed before the HNSW index.

The first execution may download pretrained model weights. Embedding generation can take longer on CPU-only systems.

### 6. Launch the Application

```bash
python -m streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

Streamlit may select a different local port if the default port is already in use.

---

## Reproducing the Experiments

After downloading the dataset and constructing the indexes, execute the benchmark scripts in the following order:

```bash
python src/benchmark_lexical.py
python src/benchmark_dense.py
python src/benchmark_hnsw.py
python src/benchmark_hybrid.py
python src/benchmark_reranker.py
```

The hybrid benchmark must be executed before the reranking benchmark because the final comparison uses the generated hybrid benchmark summary.

The scripts generate aggregate metrics, per-query results and visualizations in the `results/` directory.

Cross-encoder benchmarking requires substantially more computation than lexical and dense retrieval, particularly on CPU-only systems.

### Experimental Environment

- Operating system: Windows
- Python version: 3.12.10
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Embedding dimensions: 384
- Neural inference: GPU acceleration available through CUDA
- Approximate vector retrieval: CPU-based FAISS

Latency measurements depend on hardware, model initialization, caching, software versions and runtime conditions.

---

## Automated Testing

The project includes 146 passing automated tests covering the following components:

- Text tokenization.
- Inverted index construction and persistence.
- TF-IDF and BM25 retrieval.
- Exact vector retrieval.
- HNSW indexing and retrieval.
- Hybrid rank fusion.
- Cross-encoder reranking pipeline.
- Information retrieval evaluation metrics.

Run the test suite:

```bash
python -m unittest discover -s tests
```

Additional development checks:

```bash
python -m pip check
python -m compileall -q src tests app.py
```

All 146 tests, dependency consistency checks and Python compilation checks passed in the local development environment.

The Streamlit application was also tested manually for search execution, result rendering and benchmark visualization.

---

## Limitations

- Evaluation is limited to SciFact and does not establish generalization across other domains or substantially larger document collections.
- Retrieval configurations were compared on the test split without independent validation-based parameter selection or statistical significance testing.
- Pretrained transformer models are used without task-specific fine-tuning.
- Latency measurements are hardware-dependent and include results from separate benchmark runs.
- Raw scores from different retrieval methods are not calibrated confidence estimates.
- The application retrieves relevant scientific documents rather than independently verifying scientific claims.
- Large-scale deployment and independent clean-environment reproduction have not yet been evaluated.

---

## Future Work

- Evaluate retrieval effectiveness across additional BEIR datasets.
- Tune hybrid retrieval weights and reranking depth using a separate validation split.
- Investigate statistical significance and confidence intervals for observed ranking improvements.
- Benchmark HNSW on larger document collections.
- Explore adaptive reranking to reduce inference costs while maintaining retrieval quality.
- Add continuous integration for automated testing.

---

## References

1. Robertson, S., & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. *Foundations and Trends in Information Retrieval, 3*(4), 333–389.  
   https://doi.org/10.1561/1500000019

2. Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *Proceedings of EMNLP-IJCNLP 2019*.  
   https://arxiv.org/abs/1908.10084

3. Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., & Zhou, M. (2020). MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers. *Advances in Neural Information Processing Systems*.  
   https://arxiv.org/abs/2002.10957

4. Malkov, Y. A., & Yashunin, D. A. (2020). Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 42*(4), 824–836.  
   https://arxiv.org/abs/1603.09320

5. Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009). Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. *Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval*.  
   https://doi.org/10.1145/1571941.1572114

6. Thakur, N., Reimers, N., Rücklé, A., Srivastava, A., & Gurevych, I. (2021). BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models. *NeurIPS Datasets and Benchmarks*.  
   https://arxiv.org/abs/2104.08663

7. Wadden, D., Lin, S., Lo, K., Wang, L. L., van Zuylen, M., Cohan, A., & Hajishirzi, H. (2020). Fact or Fiction: Verifying Scientific Claims. *Proceedings of EMNLP 2020*.  
   https://arxiv.org/abs/2004.14974

8. Nogueira, R., & Cho, K. (2019). Passage Re-ranking with BERT. *arXiv preprint*.  
   https://arxiv.org/abs/1901.04085

9. Järvelin, K., & Kekäläinen, J. (2002). Cumulated Gain-Based Evaluation of IR Techniques. *ACM Transactions on Information Systems, 20*(4), 422–446.  
   https://doi.org/10.1145/582415.582418

### Libraries and Model Documentation

- [Sentence Transformers](https://www.sbert.net/)
- [all-MiniLM-L6-v2 Model Card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [FAISS](https://github.com/facebookresearch/faiss)
- [PyTorch](https://pytorch.org/)
- [BEIR](https://github.com/beir-cellar/beir)
- [SciFact](https://github.com/allenai/scifact)
- [Streamlit](https://streamlit.io/)
- [Vega-Altair](https://altair-viz.github.io/)

---

## Acknowledgments

This project uses the SciFact dataset distributed through BEIR, pretrained Sentence Transformers models and open-source libraries including FAISS and PyTorch.

The underlying datasets, pretrained models and third-party libraries remain subject to their respective licenses.


## Author

Swastika Dash

Indian Institute of Technology Kharagpur

A personal research and learning project exploring information retrieval, semantic search and efficient retrieval architectures through algorithmic implementation, experimental benchmarking and empirical evaluation.
