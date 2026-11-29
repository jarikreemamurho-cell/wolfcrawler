#!/usr/bin/env python3
"""
Wolfcrawler - a focused web crawler.

Give it a topic (keywords) and optionally some seed URLs. It crawls the web,
visits the most promising links first, scores every page for relevance to
your topic, and saves the best matches with snippets.

Install:   pip install requests beautifulsoup4
Examples:
    python wolfcrawler.py "linear algebra machine learning"
    python wolfcrawler.py "python pandas tutorial" --seeds https://pandas.pydata.org --max-pages 50
    python wolfcrawler.py "prime numbers" --depth 2 --same-domain --min-score 0.2
"""

import argparse
import csv
import heapq
import itertools
import json
import math
import os
import re
import shutil
import sys
import threading
import time
from collections import Counter
from urllib.parse import urljoin, urldefrag, urlparse, quote_plus, parse_qs, unquote
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

USER_AGENT = "Mozilla/5.0 (compatible; Wolfcrawler/1.0; educational project)"
TIMEOUT = 10
MAX_BYTES = 2_000_000  # skip pages bigger than ~2 MB

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "of", "to", "in", "on", "at",
    "for", "with", "by", "from", "is", "are", "was", "were", "be", "been", "it",
    "this", "that", "these", "those", "as", "so", "do", "does", "did", "how",
    "what", "why", "when", "where", "who", "which", "i", "you", "he", "she",
    "we", "they", "my", "your", "our", "their", "not", "no", "can", "will",
}

SKIP_EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".ico", ".pdf", ".zip",
    ".rar", ".mp3", ".mp4", ".avi", ".mov", ".css", ".js", ".exe", ".dmg",
)


# ----------------------------------------------------------------------------
# Text + relevance maths
# ----------------------------------------------------------------------------
def tokenize(text):
    words = re.findall(r"[a-z0-9']+", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 1]


def relevance(query_terms, tokens):
    """
    Score in [0, 1] combining:
      - coverage: what fraction of the distinct query terms appear on the page
      - cosine similarity between log-scaled term-frequency vectors
    """
    if not tokens or not query_terms:
        return 0.0

    q = Counter(query_terms)
    d = Counter(tokens)

    coverage = sum(1 for t in q if t in d) / len(q)

    def w(count):
        return 1 + math.log(count)

    dot = sum(w(q[t]) * w(d[t]) for t in q if t in d)
    nq = math.sqrt(sum(w(c) ** 2 for c in q.values()))
    nd = math.sqrt(sum(w(c) ** 2 for c in d.values()))
    cosine = dot / (nq * nd) if nq and nd else 0.0

    # Cosine is tiny on long pages, so scale it up before blending.
    return 0.6 * coverage + 0.4 * min(1.0, cosine * 8)


def best_snippets(text, query_terms, limit=3):
    """Return the sentences that contain the most query terms."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    scored = []
    qset = set(query_terms)
    for s in sentences:
        if not 30 <= len(s) <= 400:
            continue
        hits = len(qset & set(tokenize(s)))
        if hits:
            scored.append((hits, s.strip()))
    scored.sort(key=lambda x: -x[0])
    return [s for _, s in scored[:limit]]


# ----------------------------------------------------------------------------
# Polite fetching
# ----------------------------------------------------------------------------
class Fetcher:
    def __init__(self, delay):
        self.delay = delay
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.robots = {}
        self.last_hit = {}

    def allowed(self, url):
        parts = urlparse(url)
        base = f"{parts.scheme}://{parts.netloc}"
        if base not in self.robots:
            rp = RobotFileParser()
            rp.set_url(base + "/robots.txt")
            try:
                resp = self.session.get(base + "/robots.txt", timeout=TIMEOUT)
                if resp.status_code == 200:
                    rp.parse(resp.text.splitlines())
                else:
                    rp.parse([])  # no robots.txt -> everything allowed
            except requests.RequestException:
                rp.parse([])
            self.robots[base] = rp
        return self.robots[base].can_fetch(USER_AGENT, url)

    def get(self, url):
        """
        Fetch a page. Returns (html, None) on success, or (None, reason) so the
        caller can say WHY a page was skipped. Waits between hits to one host.
        """
        host = urlparse(url).netloc
        wait = self.delay - (time.time() - self.last_hit.get(host, 0))
        if wait > 0:
            time.sleep(wait)
        self.last_hit[host] = time.time()
        try:
            resp = self.session.get(url, timeout=TIMEOUT, stream=True)
            if resp.status_code != 200:
                return None, f"HTTP {resp.status_code}"
            if "text/html" not in resp.headers.get("Content-Type", ""):
                return None, "not a web page"
            content = resp.raw.read(MAX_BYTES, decode_content=True)
            return content.decode(resp.encoding or "utf-8", errors="replace"), None
        except Exception as e:  # network errors, timeouts, bad encodings...
            return None, type(e).__name__


# ----------------------------------------------------------------------------
# Seeds from search
# ----------------------------------------------------------------------------
def search_seeds(query, n=10):
    """Grab starting URLs from DuckDuckGo's HTML endpoint (best effort)."""
    url = "https://html.duckduckgo.com/html/?q=" + quote_plus(query)
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=TIMEOUT)
        if resp.status_code != 200:
            return []
        soup = BeautifulSoup(resp.text, "html.parser")
        seeds = []
        for a in soup.select("a.result__a"):
            href = a.get("href", "")
            if "uddg=" in href:
                href = unquote(parse_qs(urlparse(href).query).get("uddg", [""])[0])
            if href.startswith("http"):
                seeds.append(href)
            if len(seeds) >= n:
                break
        return seeds
    except Exception:
        return []


def wikipedia_seeds(query, n=5):
    """Reliable backup seeds: Wikipedia's own search API (crawler-friendly)."""
    try:
        resp = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={"action": "query", "list": "search", "srsearch": query,
                    "srlimit": n, "format": "json"},
            headers={"User-Agent": USER_AGENT},
            timeout=TIMEOUT,
        )
        hits = resp.json()["query"]["search"]
        return ["https://en.wikipedia.org/wiki/" + quote_plus(h["title"].replace(" ", "_"), safe="_")
                for h in hits]
    except Exception:
        return []


# ----------------------------------------------------------------------------
# Spider animation
# ----------------------------------------------------------------------------
class SpiderAnimation:
    """
    A little spider scuttling back and forth along a strand of web, with a live
    status line next to it. Runs in a background thread, so it keeps moving even
    while the crawler is waiting on the network.

    Use log() instead of print() while it is running so text doesn't collide
    with the animation. If the output isn't a terminal (e.g. redirected to a
    file), the animation switches off and log() just prints.
    """

    FRAMES = ["/\\(oo)/\\", "-/(oo)\\-", "\\/(oo)\\/", "-\\(oo)/-"]
    TRACK = 26      # length of the web strand
    FPS_DELAY = 0.12

    def __init__(self, enabled=True):
        self.enabled = enabled and sys.stdout.isatty()
        self.status = "waking up..."
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = None
        if self.enabled and os.name == "nt":
            os.system("")  # lets Windows terminals understand ANSI codes

    def start(self):
        if self.enabled:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def set_status(self, text):
        self.status = text

    def _run(self):
        tick = 0
        span = self.TRACK
        while not self._stop.is_set():
            # Bounce back and forth: 0 -> TRACK -> 0 -> ...
            p = tick % (2 * span)
            pos = p if p <= span else 2 * span - p
            spider = self.FRAMES[tick % len(self.FRAMES)]
            line = f"{'~' * pos}{spider}{'~' * (span - pos)}  {self.status}"
            cols = shutil.get_terminal_size((80, 20)).columns
            with self._lock:
                sys.stdout.write("\r\033[K" + line[: cols - 1])
                sys.stdout.flush()
            tick += 1
            time.sleep(self.FPS_DELAY)

    def log(self, message=""):
        """Print a line without garbling the animation."""
        with self._lock:
            if self.enabled:
                sys.stdout.write("\r\033[K")
            print(message)
            sys.stdout.flush()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join()
        if self.enabled:
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()


# ----------------------------------------------------------------------------
# The crawler
# ----------------------------------------------------------------------------
def normalise(url):
    url, _ = urldefrag(url)
    return url.rstrip("/")


def crawl(query, seeds, max_pages, max_depth, delay, same_domain, min_score, anim):
    query_terms = tokenize(query)
    if not query_terms:
        raise SystemExit("Query has no usable keywords.")

    fetcher = Fetcher(delay)
    counter = itertools.count()  # tie-breaker for the heap
    frontier = []  # (negative priority, order, url, depth)
    seen = set()
    seed_domains = {urlparse(s).netloc for s in seeds}

    for s in seeds:
        s = normalise(s)
        seen.add(s)
        heapq.heappush(frontier, (-1.0, next(counter), s, 0))

    results = []              # pages that passed min_score
    closest = []              # every page we scored (used as a fallback)
    skipped = Counter()       # why pages were skipped
    visited = 0
    attempts = 0

    while frontier and visited < max_pages and attempts < max_pages * 4:
        neg_priority, _, url, depth = heapq.heappop(frontier)
        attempts += 1
        anim.set_status(f"[{visited}/{max_pages}] {len(results)} hits | crawling {url[:60]}")

        if not fetcher.allowed(url):
            skipped["blocked by robots.txt"] += 1
            anim.log(f"  skipped (robots.txt)  {url[:80]}")
            continue
        html, reason = fetcher.get(url)
        if html is None:
            skipped[reason] += 1
            anim.log(f"  skipped ({reason})  {url[:80]}")
            continue
        visited += 1

        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript", "nav", "footer"]):
            tag.decompose()
        title = soup.title.get_text(strip=True) if soup.title else url
        text = " ".join(soup.get_text(" ").split())

        score = relevance(query_terms, tokenize(title + " " + text))
        anim.log(f"[{visited}/{max_pages}] d={depth} score={score:.2f}  {url[:90]}")

        page = {
            "url": url,
            "title": title,
            "score": round(score, 4),
            "depth": depth,
            "snippets": best_snippets(text, query_terms),
        }
        closest.append(page)
        if score >= min_score:
            results.append(page)

        if depth >= max_depth:
            continue

        # Queue links: priority = page score + bonus for query words in the anchor/URL
        for a in soup.find_all("a", href=True):
            link = normalise(urljoin(url, a["href"]))
            parts = urlparse(link)
            if parts.scheme not in ("http", "https") or link in seen:
                continue
            if parts.path.lower().endswith(SKIP_EXTENSIONS):
                continue
            if same_domain and parts.netloc not in seed_domains:
                continue
            seen.add(link)
            hint = tokenize(a.get_text(" ") + " " + parts.path.replace("/", " ").replace("-", " "))
            link_bonus = relevance(query_terms, hint)
            priority = 0.6 * score + 0.4 * link_bonus
            heapq.heappush(frontier, (-priority, next(counter), link, depth + 1))

    results.sort(key=lambda r: -r["score"])
    closest.sort(key=lambda r: -r["score"])
    return results, closest, skipped, visited


def save(results, base="results"):
    with open(f"{base}.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    with open(f"{base}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["score", "title", "url", "depth", "top_snippet"])
        for r in results:
            writer.writerow([r["score"], r["title"], r["url"], r["depth"],
                             r["snippets"][0] if r["snippets"] else ""])


def main():
    p = argparse.ArgumentParser(description="Wolfcrawler - focused web crawler")
    p.add_argument("query", help="What to look for, e.g. 'eigenvalues python numpy'")
    p.add_argument("--seeds", nargs="*", default=[], help="Starting URLs (otherwise a web search is used)")
    p.add_argument("--max-pages", type=int, default=30, help="Max pages to visit")
    p.add_argument("--depth", type=int, default=2, help="How many links deep to follow")
    p.add_argument("--delay", type=float, default=1.0, help="Seconds between hits to the same site")
    p.add_argument("--same-domain", action="store_true", help="Stay on the seed sites")
    p.add_argument("--min-score", type=float, default=0.3, help="Only keep pages scoring above this (0-1)")
    p.add_argument("--out", default="results", help="Output file name (without extension)")
    p.add_argument("--no-animation", action="store_true", help="Turn off the spider animation")
    args = p.parse_args()

    anim = SpiderAnimation(enabled=not args.no_animation)
    anim.start()
    try:
        anim.set_status("searching for starting points...")
        if args.seeds:
            seeds = args.seeds
        else:
            # Web search first, plus Wikipedia as a reliable backup.
            seeds = list(dict.fromkeys(search_seeds(args.query) + wikipedia_seeds(args.query)))
        if not seeds:
            raise SystemExit("No seeds found. Pass some with --seeds https://...")
        anim.log(f"Starting from {len(seeds)} seed(s)\n")

        results, closest, skipped, visited = crawl(
            args.query, seeds, args.max_pages, args.depth,
            args.delay, args.same_domain, args.min_score, anim)

        note = ""
        if not results and closest:
            # Never come back empty-handed: fall back to the best pages seen.
            results = closest[:10]
            note = (f"Nothing scored {args.min_score} or higher, so these are the "
                    f"closest matches instead.")
        anim.set_status("saving results...")
        save(results, args.out)
    finally:
        anim.stop()

    print(f"\nDone. Read {visited} page(s); saved {len(results)} to {args.out}.json and {args.out}.csv")
    if skipped:
        print("Skipped: " + ", ".join(f"{n} x {why}" for why, n in skipped.most_common()))
    if visited == 0:
        print("\nNo pages could be read. Check your internet connection, or try "
              "your own starting pages with --seeds https://...")
    if note:
        print(note)
    print()
    for r in results[:10]:
        print(f"{r['score']:.2f}  {r['title'][:70]}\n      {r['url']}")


if __name__ == "__main__":
    main()
