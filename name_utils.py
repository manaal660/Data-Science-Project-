"""Name style score helpers, shared by Notebook 2 (training) and app.py (scoring)."""
import numpy as np
import pandas as pd

NAME_CAT_COLS = ["main_category"]
NAME_NUM_COLS = ["n_chars", "n_words", "avg_word_len", "has_digit", "has_question",
                 "has_colon", "has_hyphen", "n_caps_words", "starts_with_the"]
NAME_FEATURES = NAME_CAT_COLS + NAME_NUM_COLS


def name_features(names, categories):
    """names: list of strings. categories: one category string or a list (same length)."""
    names = [str(n) for n in names]
    if isinstance(categories, str):
        categories = [categories] * len(names)
    s = pd.Series(names).str.strip()
    words = s.str.split()
    df = pd.DataFrame({
        "main_category": list(categories),
        "n_chars": s.str.len(),
        "n_words": words.str.len(),
        "avg_word_len": words.apply(lambda w: float(np.mean([len(x) for x in w])) if w else 0.0),
        "has_digit": s.str.contains(r"\d").astype(int),
        "has_question": s.str.contains(r"\?").astype(int),
        "has_colon": s.str.contains(":").astype(int),
        "has_hyphen": s.str.contains("-").astype(int),
        "n_caps_words": words.apply(lambda w: sum(x.isupper() and len(x) > 1 for x in w)),
        "starts_with_the": s.str.lower().str.startswith("the ").astype(int),
    })
    return df[NAME_FEATURES]


def score_names(model, ref, names, category):
    """Style score 0-100: the share of past Kickstarter titles in this category
    that the model rated lower. Relative, not a probability of success."""
    if not names:
        return []
    X = name_features(names, category)
    probs = model.predict_proba(X)[:, 1]
    refs = ref.get(category)
    if refs is None or len(refs) == 0:
        return [50] * len(names)
    return [int(round(100 * np.searchsorted(refs, p) / len(refs))) for p in probs]