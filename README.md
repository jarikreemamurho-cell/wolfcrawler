# wolfcrawler

A focused web crawler. Give it a topic and it visits the most promising links first, scores every page for relevance, and saves the best matches with snippets.

- Relevance score blends keyword coverage with cosine similarity
- Priority queue: the most promising links are crawled first
- Polite: obeys robots.txt and waits between requests to the same site
- Saves results to JSON and CSV

## Install

    pip install -r requirements.txt

## Usage

    python wolfcrawler.py "linear algebra machine learning"
    python wolfcrawler.py "python pandas tutorial" --seeds https://pandas.pydata.org --max-pages 50
    python wolfcrawler.py "prime numbers" --depth 2 --same-domain --min-score 0.2
