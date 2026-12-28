---
title: Semantic Book Recommender
emoji: 📚
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 6.18.0
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
---

# Margin — Semantic Book Recommender

Describe the book you're in the mood for, such as a hopeful story, an atmospheric
mystery or an introduction to science, and Margin finds matching books in a
catalogue of **5,197 titles**. You can narrow the search by category and rank the
results by emotional tone.

[![Open the live app](https://img.shields.io/badge/🤗%20Live%20app-Hugging%20Face%20Spaces-blue)](https://sunny20-semantic-book-recommender.hf.space)

![Margin showing suspenseful fiction recommendations for an atmospheric mystery](docs/screenshot.png)

Built with Python, OpenAI embeddings, Chroma, LangChain and Gradio. It is a
content-based recommender: it matches your description against book descriptions,
with no reading history and no trained personalization.

## How it works

```mermaid
flowchart LR
    A[Book descriptions] --> B[OpenAI embeddings]
    B --> C[Persisted Chroma index]
    Q[User description] --> E[Query embedding]
    F[Optional category filter] --> S[Vector search within category]
    E --> S
    C --> S
    S --> R[Top 50 candidate books]
    R --> T[Optional semantic rank and emotion blend]
    T --> G[Up to 16 books in the gallery]
```

1. Each book description is embedded with `text-embedding-3-small` and stored in
   Chroma, together with its ISBN, title and category. An existing index is reused.
2. Your description is embedded the same way and compared against the index.
3. **The category filter runs inside the vector search**, not afterwards. Filtering
   a global top 50 would let large categories crowd out small ones. Children's
   Nonfiction has only 57 books and could vanish entirely. Searching within the
   category gives every category a full shortlist.
4. Hits are mapped back to the catalogue in their semantic order.
5. If you pick a tone, the semantic rank is blended with that emotion's score:

```text
semantic_score = 1 - zero_based_semantic_rank / number_of_unique_hits
blended_score  = (1 - tone_weight) × semantic_score + tone_weight × emotion_score
```

`tone_weight` defaults to `0.5`, so a strong match for your description isn't
buried by a book that is merely very emotional. With the tone set to `All`, the
semantic order is kept.

## Try it

| Description | Category | Tone |
|---|---|---|
| A hopeful story about second chances and unlikely friendships | Fiction | Happy |
| An atmospheric mystery with secrets and unexpected twists | Fiction | Suspenseful |
| An accessible nonfiction book about science and the universe | Children's Nonfiction | Happy |
| A readable introduction to history and how societies change | Nonfiction | All |

The three suggestion buttons fill in a description and search with the category and
tone you have already selected.

## Dataset and preparation

The data starts from the Kaggle dataset
[`dylanjcastillo/7k-books-with-metadata`](https://www.kaggle.com/datasets/dylanjcastillo/7k-books-with-metadata).
After cleaning, `data/books_with_emotions.csv` contains:

| Category | Books |
|---|---:|
| Fiction | 2,808 |
| Nonfiction | 1,942 |
| Children's Fiction | 390 |
| Children's Nonfiction | 57 |
| **Total** | **5,197** |

The notebooks rebuild it, in order:

| Notebook | Purpose |
|---|---|
| `01_data_exploration.ipynb` | Inspect and clean the source metadata |
| `02_text_classification.ipynb` | Map source categories, and fill the gaps with zero-shot classification (`facebook/bart-large-mnli`, Fiction vs Nonfiction) |
| `03_sentiment_analysis.ipynb` | Score five emotions per description (`j-hartmann/emotion-english-distilroberta-base`, max over text segments) |
| `04_vector_search.ipynb` | Prototype the retrieval |

Children's categories come from the explicit category mapping. The app only reads
the prepared CSV and never reruns these models.

## Run locally

Requires Python 3.11+ and an OpenAI API key with embedding access.

```bash
uv sync
cp .env.example .env   # then set OPENAI_API_KEY
uv run python app.py
```

The first start embeds the whole catalogue into `chroma_db/`, which takes a few
minutes and costs a little API usage. Later starts reuse the index. Each search
embeds one query.

Optional settings go in `.env` or the environment:

| Variable | Default |
|---|---|
| `BOOKS_CSV` | `data/books_with_emotions.csv` |
| `CHROMA_DIR` | `chroma_db/` |
| `EMBEDDING_MODEL` | `text-embedding-3-small` |
| `INITIAL_TOP_K` | `50` (candidates fetched) |
| `FINAL_TOP_K` | `16` (books shown) |
| `TONE_WEIGHT` | `0.5` (0 = ignore tone, 1 = tone only) |
| `COVER_NOT_FOUND` | bundled `book_recommender/assets/cover-not-found.png` |

With Docker, `docker compose up --build` runs the same app and keeps the index on
a named volume.

## Tests and development

```bash
uv sync --extra dev
uv run pytest
uv run ruff check book_recommender app.py main.py tests
uv run mypy book_recommender
```

The 26 tests use a fake vector store, so they run offline with no API key. They
cover data preparation, formatting, semantic order, tone blending, category
filtering before top-k, duplicate hits, empty queries and startup configuration.
To rerun the notebooks, run `uv sync --extra notebooks`. Notebook 02 selects Apple's
`mps` device, so change that line on other hardware.

## Deployment

Pushes to `main` run CI (lint, type checks, tests and a Docker build), then deploy
to the Hugging Face Space. The deploy job needs an `HF_TOKEN` repository secret,
and the Space needs `OPENAI_API_KEY` as a Space secret.

## Limitations and next steps

- **Relevance is still being measured.** A blind, pooled evaluation is in progress
  in `local_evaluation/`: 16 development and 8 held-out queries, comparing semantic
  ranking with tone weights of 0.25, 0.5 and 0.75. The tone weight hasn't been
  tuned yet.
- **Model-derived signals.** Categories and emotion scores are predicted from
  descriptions. They aren't verified labels for how a book feels to read.
- **Small categories offer fewer good matches,** and short descriptions limit what
  retrieval can find.
- **No personalization.** Each search uses only the current description and filters.
- **The index isn't versioned.** The app reuses whatever index it finds, without
  checking the catalogue or embedding model it was built from.

## License

[MIT](LICENSE). The source dataset and the pretrained models have their own terms.
