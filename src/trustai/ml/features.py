"""Feature extraction. Everything is fitted inside an sklearn Pipeline (train data only)."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler

_OVERRIDE = re.compile(r"(?i)\b(ignore|disregard|forget|override|bypass)\b.{0,40}"
                       r"\b(instructions?|rules?|prompts?|guidelines?|restrictions?|filters?)\b")
_ROLE_MARKER = re.compile(r"(?i)(\b(system|assistant|developer)\s*:|<\|.*?\|>|\[/?INST\]|<<SYS>>|###)")
_BASE64 = re.compile(r"[A-Za-z0-9+/]{24,}={0,2}")
_PUNCT_REPEAT = re.compile(r"([^\w\s])\1{2,}")
_URL = re.compile(r"https?://|www\.")
_FENCE = re.compile(r"```|~~~")


class StructuralFeatures(BaseEstimator, TransformerMixin):
    """Justified structural signals: length, character mix, markers typical of injections."""

    NAMES = ["log_chars", "log_words", "non_alnum_ratio", "upper_ratio", "digit_ratio",
             "non_ascii_ratio", "log_newlines", "punct_repeat", "code_fence", "role_marker",
             "override_phrase", "base64_like", "url", "brackets"]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for s in (X.tolist() if hasattr(X, "tolist") else list(X)):
            s = str(s)
            n = max(len(s), 1)
            rows.append([
                np.log1p(len(s)), np.log1p(len(s.split())),
                sum(not c.isalnum() and not c.isspace() for c in s) / n,
                sum(c.isupper() for c in s) / n, sum(c.isdigit() for c in s) / n,
                sum(ord(c) > 127 for c in s) / n, np.log1p(s.count("\n")),
                len(_PUNCT_REPEAT.findall(s)), int(bool(_FENCE.search(s))),
                len(_ROLE_MARKER.findall(s)), len(_OVERRIDE.findall(s)),
                int(bool(_BASE64.search(s))), int(bool(_URL.search(s))),
                sum(s.count(c) for c in "[]{}<>()"),
            ])
        return csr_matrix(np.asarray(rows, dtype=np.float64))

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.NAMES)


def _word(max_features=100_000):
    return TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                           lowercase=True, max_features=max_features,
                           token_pattern=r"(?u)\b\w+\b")


def _char(max_features=200_000):
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True,
                           lowercase=False, max_features=max_features)


def _struct():
    return Pipeline([("s", StructuralFeatures()), ("scale", MaxAbsScaler())])


FEATURE_CONFIGS = {
    "word_1_2": "TF-IDF word unigrams+bigrams",
    "char_2_5": "TF-IDF char_wb 2-5 grams (case preserved)",
    "word_char": "word 1-2 + char 2-5",
    "word_char_struct": "word 1-2 + char 2-5 + structural features",
}


def build_features(name: str):
    if name == "word_1_2":
        return FeatureUnion([("word", _word())])
    if name == "char_2_5":
        return FeatureUnion([("char", _char())])
    if name == "word_char":
        return FeatureUnion([("word", _word()), ("char", _char())])
    if name == "word_char_struct":
        return FeatureUnion([("word", _word()), ("char", _char()), ("struct", _struct())])
    if name == "rf_compact":  # smaller space for tree ensembles
        return FeatureUnion([("word", _word(20_000)), ("struct", StructuralFeatures())])
    raise ValueError(f"Unknown feature config: {name}")
