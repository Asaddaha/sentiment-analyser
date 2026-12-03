# Sentiment Analyser — Positive or Negative?

Reads a comment and labels it **positive**, **negative** or **neutral** — the classic NLP sentiment-detection task, in a small stdlib-only Python demo. No API keys, no downloads.

## How it works

1. **Tokenise** — lowercase word tokens.
2. **Score the feeling words** — a small lexicon of positive/negative words, +1 / −1 each.
3. **Handle negation** — "not good" flips to negative, "not bad" flips to positive.
4. **Label** — score > 0 positive, < 0 negative, 0 neutral.

This is a teaching demo of how sentiment detection works. For production accuracy, swap the lexicon for a trained model (scikit-learn TF-IDF + classifier, or a Transformers pipeline).

## Tech used

- Python (standard library only)

## How to run

```bash
# Demo comments
python main.py --demo

# Your own comment
python main.py "This tutorial is amazing, super helpful!"

# A file with one comment per line
python main.py --file comments.txt
```

## Tests

```bash
python -m unittest
# or, with pytest installed:
pytest
```

## Related

- 30-second explainer of NLP sentiment detection: [TikTok @tensoricaisolutions](https://www.tiktok.com/@tensoricaisolutions/video/7714738310849105153)
- More daily AI skills videos: [@tensoricaisolutions](https://www.tiktok.com/@tensoricaisolutions)
