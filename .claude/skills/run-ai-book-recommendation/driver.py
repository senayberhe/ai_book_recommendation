"""Agent driver for the Semantic Book Recommender (Gradio app).

Run from the repo root. Subcommands:

  start [--offline] [--port N]   launch the app in the background, wait until it serves
  stop                           stop the background app started by `start`
  status                         print whether the app is up
  query TEXT [--category C] [--tone T]
                                 call the running app's /recommend_books API, print results
  shot [TEXT] [--category C] [--tone T] [--out PATH] [--width W]
                                 drive the real UI in Chrome (type, pick filters, click),
                                 wait for covers, save a full-page screenshot
  serve [--offline] [--port N]   run the app in the foreground (what `start` spawns)

`--offline` swaps the OpenAI-backed Chroma store for a keyword-overlap store over the
real CSV: no API key, no network, no cost. Rankings are crude but every UI path runs.

`start`/`stop`/`status`/`query`/`serve` use the project venv (.venv/bin/python).
`shot` needs only Playwright: uv run --no-project --with playwright python <this file> shot
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parent
REPO = SKILL_DIR.parents[2]
RUN_DIR = SKILL_DIR / "run"
SHOTS_DIR = SKILL_DIR / "shots"
PID_FILE = RUN_DIR / "server.pid"
LOG_FILE = RUN_DIR / "server.log"
PORT_FILE = RUN_DIR / "server.port"
DEFAULT_PORT = 7861  # not 7860, so it never collides with a copy you started by hand


def _port(args_port: int | None) -> int:
    if args_port:
        return args_port
    if PORT_FILE.exists():
        return int(PORT_FILE.read_text().strip())
    return DEFAULT_PORT


def _up(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


# ---------------------------------------------------------------- offline store
class KeywordStore:
    """Stand-in for Chroma: ranks descriptions by shared words with the query."""

    STOP = set("a an the and or of to in on with for about by is it its that this".split())

    def __init__(self, books) -> None:
        from book_recommender.data import create_documents

        self.docs = create_documents(books)
        self.tokens = [self._tok(d.page_content) for d in self.docs]

    def _tok(self, text: str) -> set[str]:
        return {w for w in re.findall(r"[a-z]+", text.lower()) if w not in self.STOP}

    def similarity_search(self, query, k, *, filter=None):
        q = self._tok(query)
        scored = [
            (len(q & toks), i)
            for i, toks in enumerate(self.tokens)
            if filter is None or self.docs[i].metadata["category"] == filter["category"]
        ]
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [self.docs[i] for score, i in scored[:k] if score > 0]


def serve(offline: bool, port: int) -> None:
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
    os.environ["GRADIO_SERVER_PORT"] = str(port)
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    if not offline:
        import app

        app.main()
        return
    from book_recommender.data import load_books
    from book_recommender.recommender import BookRecommender
    from book_recommender.ui import DASHBOARD_CSS, build_dashboard, dashboard_theme

    books = load_books()
    rec = BookRecommender(books=books, vector_store=KeywordStore(books))
    print("OFFLINE mode: keyword store, no OpenAI calls", flush=True)
    build_dashboard(rec).launch(theme=dashboard_theme(), css=DASHBOARD_CSS)


def start(offline: bool, port: int) -> None:
    if PID_FILE.exists():
        sys.exit(f"already started (pid {PID_FILE.read_text().strip()}); run `stop` first")
    if _up(port):
        sys.exit(f"something already serves port {port}; pass --port")
    RUN_DIR.mkdir(exist_ok=True)
    cmd = [str(REPO / ".venv/bin/python"), str(Path(__file__)), "serve", "--port", str(port)]
    if offline:
        cmd.append("--offline")
    log = open(LOG_FILE, "w")
    proc = subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    PID_FILE.write_text(str(proc.pid))
    PORT_FILE.write_text(str(port))
    for _ in range(180):
        if _up(port):
            print(f"up: http://127.0.0.1:{port}/  (pid {proc.pid}, log {LOG_FILE})")
            return
        if proc.poll() is not None:
            PID_FILE.unlink()
            sys.exit(f"app exited with {proc.returncode}; tail of log:\n"
                     + "".join(LOG_FILE.read_text().splitlines(True)[-25:]))
        time.sleep(1)
    sys.exit(f"timed out waiting for port {port}; see {LOG_FILE}")


def stop() -> None:
    if not PID_FILE.exists():
        print("not running (no pid file)")
        return
    pid = int(PID_FILE.read_text().strip())
    try:
        os.killpg(pid, signal.SIGTERM)
        print(f"stopped pid {pid}")
    except ProcessLookupError:
        print(f"pid {pid} already gone")
    PID_FILE.unlink()


def query(text: str, category: str, tone: str, port: int) -> None:
    from gradio_client import Client

    # download_files=False: otherwise the client fetches every cover URL and dies on the
    # first Google Books 404 or on the 403 for the missing cover-not-found.jpg placeholder.
    client = Client(f"http://127.0.0.1:{port}/", verbose=False, download_files=False)
    gallery, status, _empty = client.predict(text, category, tone, api_name="/recommend_books")
    print(status)
    # The handler returns gr.update(...), so the client gets {"__type__": "update", "value": [...]}
    items = gallery.get("value") or [] if isinstance(gallery, dict) else gallery or []
    for item in items:
        caption = (item.get("caption") or "").split("\n")
        print(f"- {caption[0]}  |  {caption[1] if len(caption) > 1 else ''}")


def shot(text: str | None, category: str, tone: str, out: str | None, port: int,
         width: int) -> None:
    from playwright.sync_api import sync_playwright

    SHOTS_DIR.mkdir(exist_ok=True)
    out_path = Path(out) if out else SHOTS_DIR / f"shot-{int(time.time())}.png"
    with sync_playwright() as p:
        # channel="chrome" uses the installed Google Chrome: no browser download.
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": width, "height": 900})
        page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")
        page.locator("#book-query textarea").wait_for()
        for label, value in (("Choose a category", category), ("Set the mood", tone)):
            if value != "All":
                page.get_by_label(label).click()
                page.get_by_role("option", name=value, exact=True).click()
        if text:
            page.locator("#book-query textarea").fill(text)
            page.locator("#search-button").click()
            # Either covers render, or the status line changes to an empty/error message.
            page.wait_for_function(
                """() => document.querySelector('#book-gallery .thumbnail-item img') ||
                         !/Good stories are worth finding/.test(
                           document.querySelector('#result-status')?.innerText || '')""",
                timeout=60_000,
            )
            # Don't trust "networkidle" here: Gradio's queue holds a streaming request open.
            # Wait until every cover <img> has finished (loaded or failed), then let it paint.
            page.wait_for_function(
                """() => [...document.querySelectorAll('#book-gallery img')]
                           .every(i => i.complete)""",
                timeout=30_000,
            )
            page.wait_for_timeout(1500)
        status = page.locator("#result-status").inner_text()
        page.screenshot(path=str(out_path), full_page=True)
        browser.close()
    print(f"status: {status.strip()}")
    print(f"screenshot: {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("start", "serve"):
        s = sub.add_parser(name)
        s.add_argument("--offline", action="store_true")
        s.add_argument("--port", type=int)
    sub.add_parser("stop")
    sub.add_parser("status")
    for name in ("query", "shot"):
        s = sub.add_parser(name)
        s.add_argument("text", nargs="?" if name == "shot" else None)
        s.add_argument("--category", default="All")
        s.add_argument("--tone", default="All")
        s.add_argument("--port", type=int)
        if name == "shot":
            s.add_argument("--out")
            s.add_argument("--width", type=int, default=1280)
    a = ap.parse_args()
    if a.cmd == "serve":
        serve(a.offline, a.port or DEFAULT_PORT)
    elif a.cmd == "start":
        start(a.offline, a.port or DEFAULT_PORT)
    elif a.cmd == "stop":
        stop()
    elif a.cmd == "status":
        port = _port(None)
        print(f"port {port}: {'up' if _up(port) else 'down'}")
    elif a.cmd == "query":
        query(a.text, a.category, a.tone, _port(a.port))
    elif a.cmd == "shot":
        shot(a.text, a.category, a.tone, a.out, _port(a.port), a.width)


if __name__ == "__main__":
    main()
