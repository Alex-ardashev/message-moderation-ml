"""Portable inference. Use only JSON and the standard library in the request path."""

import hashlib
import math
import re
from collections import Counter

RATES = {"accept": 0.1, "review": 1.0, "reject": 0.6}
LENGTH_BINS = [40, 80, 120, 200, 320]
SCORE_BINS = [0.01, 0.03, 0.1, 0.3, 0.6, 0.9]


def terms(text, order):
    words = re.findall("[a-z]+", text.lower())
    if order == 2:
        return words + [a + " " + b for a, b in zip(words, words[1:])]
    return words


def term_id(term):
    return hashlib.blake2s(term.encode(), digest_size=8).hexdigest()


def decision(score, model):
    if score >= model["reject"]:
        return "reject"
    return "review" if score >= model["review"] else "accept"


def predict(text, model):
    dot = norm = 0.0
    for term, count in Counter(terms(text, model["order"])).items():
        entry = model["weights"].get(term_id(term))
        if entry:
            idf, coef = entry
            x = (1 + math.log(count)) * idf
            norm += x * x
            dot += x * coef
    logit = model["bias"] + (dot / math.sqrt(norm) if norm else 0)
    score = 1 / (1 + math.exp(-logit))
    action = decision(score, model) if norm else "review"
    return dict(
        score=score,
        action=action,
        predicted=score >= model["cutoff"],
        probability=RATES[action],
        version=model["version"],
    )
