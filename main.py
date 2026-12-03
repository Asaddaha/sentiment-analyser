"""Sentiment analyser: positive or negative, in one second.

A small lexicon-based NLP demo — no API keys, no downloads, stdlib only.
It tokenises a comment, scores the words that carry feeling, handles simple
negation ("not good"), and labels the text positive / negative / neutral.

This is a teaching demo of how sentiment detection works, not a production
model. Swap the lexicon for a trained model (scikit-learn / Transformers)
when you need real accuracy.
"""

import argparse
import re

POSITIVE_WORDS = {
    "amazing", "awesome", "best", "brilliant", "excellent", "fantastic",
    "fast", "good", "great", "happy", "helpful", "love", "loved", "nice",
    "perfect", "smooth", "superb", "thanks", "useful", "wonderful",
}

NEGATIVE_WORDS = {
    "awful", "bad", "broken", "bug", "crash", "disappointed", "error",
    "fail", "failed", "hate", "hated", "poor", "slow", "terrible",
    "useless", "worst", "wrong",
}

NEGATORS = {"not", "no", "never", "isnt", "isn't", "dont", "don't", "cant", "can't"}

TOKEN_RE = re.compile(r"[a-z']+")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, keeping apostrophes for negators like don't."""
    return TOKEN_RE.findall(text.lower())


def score_text(text: str) -> int:
    """Feeling score: +1 per positive word, -1 per negative word.

    A negator flips the next sentiment word ("not good" -> -1,
    "not bad" -> +1). Neutral text scores 0.
    """
    score = 0
    flip = False
    for token in tokenize(text):
        if token in NEGATORS:
            flip = True
            continue
        value = 0
        if token in POSITIVE_WORDS:
            value = 1
        elif token in NEGATIVE_WORDS:
            value = -1
        if value:
            score += -value if flip else value
        flip = False
    return score


def classify(text: str) -> str:
    """Label a text 'positive', 'negative' or 'neutral' from its score."""
    score = score_text(text)
    if score > 0:
        return "positive"
    if score < 0:
        return "negative"
    return "neutral"


def analyse(text: str) -> dict:
    """Full result for one text: label, score and the words that drove it."""
    tokens = tokenize(text)
    hits = [t for t in tokens if t in POSITIVE_WORDS or t in NEGATIVE_WORDS]
    return {"text": text, "label": classify(text), "score": score_text(text), "words": hits}


def analyse_many(texts: list[str]) -> list[dict]:
    return [analyse(t) for t in texts]


DEMO_COMMENTS = [
    "This tutorial is amazing, super helpful!",
    "The app is slow and keeps crashing. Terrible.",
    "Not good at all, the update broke everything.",
    "Works fine, nothing special.",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Sentiment detection: positive or negative?")
    parser.add_argument("text", nargs="*", help="comment text to analyse")
    parser.add_argument("--file", help="text file with one comment per line")
    parser.add_argument("--demo", action="store_true", help="run on built-in demo comments")
    args = parser.parse_args()

    if args.demo:
        texts = DEMO_COMMENTS
    elif args.file:
        with open(args.file, encoding="utf-8") as fh:
            texts = [line.strip() for line in fh if line.strip()]
    elif args.text:
        texts = [" ".join(args.text)]
    else:
        parser.error("give a comment, or use --demo / --file PATH")

    for result in analyse_many(texts):
        print(f"{result['label']:>8}  (score {result['score']:+d})  {result['text']}")


if __name__ == "__main__":
    main()
