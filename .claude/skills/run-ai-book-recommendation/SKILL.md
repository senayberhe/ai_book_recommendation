---
name: run-ai-book-recommendation
description: Run, start, stop, query, screenshot or smoke-test the Semantic Book Recommender ("margin") Gradio app, offline (no OpenAI key) or live. Use when asked to launch the book recommender, check a UI or recommender change in the real app, take a screenshot of it, or call its /recommend_books API.
---

# Run the Semantic Book Recommender

A Gradio app (`app.py`) over a books CSV, a persisted Chroma index (`chroma_db/`) and
OpenAI embeddings. An agent drives it with `driver.py`: it starts the app in the
background, calls its API with `gradio_client`, and drives the real UI in headless Chrome
with Playwright to take screenshots.

All paths are relative to the repo root. Verified on macOS (Apple Silicon), Dec 2026.

## Prerequisites

- The project venv at `.venv` (Python 3.11) with the project's dependencies installed.
- `uv` on PATH, to pull in Playwright for screenshots without touching `.venv`.
- Google Chrome in `/Applications`. Playwright uses it via `channel="chrome"`, so no
  browser download is needed.
- Live mode only: a **valid** `OPENAI_API_KEY` in `.env`.

## Run (agent path)

```bash
D=.claude/skills/run-ai-book-recommendation/driver.py

.venv/bin/python $D start --offline      # background launch on :7861, waits until it serves (~3 s)
.venv/bin/python $D status               # port 7861: up
.venv/bin/python $D query "a haunted house mystery with ghosts" --tone Suspenseful
.venv/bin/python $D query "space science universe" --category Nonfiction
uv run --no-project --with playwright python $D shot "a haunted house mystery with ghosts" \
    --category Fiction --tone Suspenseful \
    --out .claude/skills/run-ai-book-recommendation/shots/offline-fiction-suspense.png
.venv/bin/python $D stop
```

- **`--offline`** swaps the OpenAI-backed Chroma store for a keyword-overlap store over the
  real CSV (`KeywordStore` in the driver). The real `BookRecommender`, filters, tone
  blending and Gradio UI all run. Only the ranking is crude. It makes no network calls
  except the cover images that the browser loads from Google Books.
- **Live mode** is `start` without `--offline`. It runs `app.main()`, loads `chroma_db/`
  (no re-embedding) and makes one OpenAI embedding call per query.
- `query` prints the status line plus `- Title | by Author` per result. It exercises all
  three handler branches: results; `"   "` gives "Describe a book to get started."; and
  `"zzzqqq"` gives "No matches this time…".
- `shot` fills the textbox, picks the dropdowns by their labels ("Choose a category",
  "Set the mood"), clicks `#search-button`, waits until every cover has loaded, then
  saves a full-page PNG to `shots/` (git-ignored) and prints the status line. Run it
  with no TEXT to capture the landing page. Use `--width 400` to check the mobile layout.
- Logs go to `.claude/skills/run-ai-book-recommendation/run/server.log`. Read it after
  a "We couldn't search the shelves" status, because the real traceback is only there.

## Direct invocation (no server)

Most PRs touch `book_recommender/` internals. You can call the recommender without Gradio:

```bash
.venv/bin/python -c "
import sys; sys.path.insert(0, '.claude/skills/run-ai-book-recommendation')
from driver import KeywordStore
from book_recommender.data import load_books
from book_recommender.recommender import BookRecommender
b = load_books(); r = BookRecommender(b, KeywordStore(b))
print(r.recommend('ghosts haunted house', tone='Suspenseful')[['title','fear']].head())"
```

## Run (human path)

`.venv/bin/python app.py` serves on http://127.0.0.1:7860 in the foreground until you
press Ctrl-C. It needs a valid key, because it raises at startup only when the key is
*missing* (a wrong key still boots).

## Test

```bash
.venv/bin/python -m pytest                       # 24 tests, fake vector store, no network
.venv/bin/ruff check book_recommender tests
.venv/bin/python -m mypy book_recommender
```

## Gotchas

- **The venv was moved.** Console scripts in `.venv/bin` (`mypy`, `pytest`, `hf`,
  `book-recommender`…) have shebangs that point at the old `~/Documents/ai_book_recommendation/`
  path and fail with "bad interpreter". Use `.venv/bin/python -m <tool>` instead. `ruff`
  is a native binary, so it still works.
- **Don't use plain `uv run`** here. It would sync `.venv` to `uv.lock`. Use
  `--no-project --with playwright` for screenshots, and `.venv/bin/python` for everything else.
- **`gradio_client` needs `download_files=False`.** By default it downloads every gallery
  image and crashes on the first Google Books 404.
- **The gallery output is a `gr.update` dict**, `{"__type__": "update", "value": [...],
  "visible": ...}`, not a list. When it is hidden, `value` may be missing entirely.
- **The placeholder cover is served from Gradio's cache.** The 166 books without a
  thumbnail use `book_recommender/assets/cover-not-found.png`. Gradio copies it into
  its cache, so a hand-built `/gradio_api/file=<repo path>` URL returns 403 even though
  the page shows the image fine. Check placeholders with `shot`, not `curl`. To
  reproduce one, search "Sauron Rings of Power hobbit Bilbo Baggins Frodo": the first
  result, The Lord of the Rings, has no thumbnail.
- **Don't wait for `networkidle` after a search.** Gradio's queue keeps a streaming
  request open, so screenshots taken at "idle" show empty cover tiles. The driver waits
  until every `#book-gallery img` reports `complete`.
- **The gallery scrolls internally.** A full-page screenshot shows only the first 2 rows
  (8 of 16 books).
- The driver uses port **7861**, so it never collides with a copy you started on 7860.
  `start` refuses to run if the port is busy or a pid file already exists.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Live search shows "We couldn't search the shelves…", and `run/server.log` has `openai.AuthenticationError ... 401 invalid_api_key` | The key in `.env` is wrong or revoked. Put a valid one in `.env`, then `stop` and `start` again. Meanwhile, use `--offline`. |
| `httpx.HTTPStatusError: 404 ... books.google.com` from `query` | Create the client with `download_files=False` (the driver already does). |
| `AttributeError: 'str' object has no attribute 'get'` while parsing the gallery | You iterated the `gr.update` dict. Read `gallery["value"]`. |
| `.venv/bin/mypy: bad interpreter` | `.venv/bin/python -m mypy book_recommender` |
| `already started (pid N)` | `.venv/bin/python $D stop`. If that pid is gone, the stale pid file is removed anyway. |
