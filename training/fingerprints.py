"""Content-defined fingerprints for source documents and serialized samples."""

import re
import unicodedata

import numpy as np


def grams(tokens):
    """A 64-bit rolling fingerprint per 32-token window."""
    h = np.asarray(tokens, dtype=np.uint64) + 1
    for offset in (1, 2, 4, 8, 16):
        h = (h[:-offset] * np.uint64(pow(1000003, offset, 2**64))) + h[offset:]
    return h


def sketch(h):
    return set(h[(h >> 59) == 0].tolist())


def signature(text):
    # Character windows survive punctuation, whitespace and line-break changes.
    normalized = re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())
    h = grams(np.frombuffer(normalized.encode("utf-32le"), dtype="<u4"))
    h = h[:-32] * np.uint64(pow(1000003, 32, 2**64)) + h[32:]
    return set(h[(h >> 57) == 0].tolist())


def sentences(text):
    return {" ".join(x.casefold().split()) for x in re.split(r"(?<=[.?!])\s+", text)
            if len(x) >= 100}
