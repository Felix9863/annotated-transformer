"""The small TorchText data interface used by the original notebook.

Vocabulary ordering follows torchtext 0.12 (frequency, then lexical order).
Multi30k uses the upstream raw WMT16 splits, without a new data dependency.
"""

from collections import Counter
import gzip
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen


class Vocabulary:
    def __init__(self, tokens, default_index=None):
        self._itos = list(tokens)
        self._stoi = {token: i for i, token in enumerate(self._itos)}
        self._default_index = default_index

    def __len__(self):
        return len(self._itos)

    def __getitem__(self, token):
        if token in self._stoi:
            return self._stoi[token]
        if self._default_index is None:
            raise RuntimeError(f"Token {token!r} not found in vocabulary")
        return self._default_index

    def __call__(self, tokens):
        return [self[token] for token in tokens]

    def get_itos(self):
        return self._itos.copy()

    def get_stoi(self):
        return self._stoi.copy()

    def set_default_index(self, index):
        self._default_index = index

    def state_dict(self):
        # Plain containers are supported by torch.load(weights_only=True).
        return {"tokens": self._itos, "default_index": self._default_index}

    @classmethod
    def from_state_dict(cls, state):
        return cls(state["tokens"], state["default_index"])


def build_vocab_from_iterator(iterator, min_freq=1, specials=None):
    """Implement only the vocabulary factory options used by this project."""
    counts = Counter()
    for tokens in iterator:
        counts.update(tokens)
    specials = list(specials or [])
    tokens = [
        token
        for token, freq in sorted(counts.items(), key=lambda x: (-x[1], x[0]))
        if freq >= min_freq and token not in specials
    ]
    return Vocabulary(specials + tokens)


_PREFIX = {"train": "train", "valid": "val", "test": "test_2016_flickr"}
_URL = (
    "https://raw.githubusercontent.com/multi30k/dataset/master/data/task1/raw"
)


def _read_language(root, prefix, language):
    path = root / f"{prefix}.{language}"
    if not path.exists():
        # Download to a separate file so interrupted/concurrent workers cannot
        # leave a partial cache file that looks like a complete split.
        temporary = None
        try:
            with urlopen(f"{_URL}/{path.name}.gz", timeout=60) as response:
                with gzip.GzipFile(fileobj=response) as source:
                    with tempfile.NamedTemporaryFile(
                        dir=root, delete=False
                    ) as target:
                        temporary = Path(target.name)
                        target.write(source.read())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    # Strip line endings only, preserving the original sentence whitespace.
    return path.read_text(encoding="utf-8").splitlines()


def Multi30k(
    root=".data/Multi30k",
    split=("train", "valid", "test"),
    language_pair=("de", "en"),
):
    """Return map-style sentence pairs, in the same order as TorchText."""
    if tuple(language_pair) not in (("de", "en"), ("en", "de")):
        raise ValueError("language_pair must be ('de', 'en') or ('en', 'de')")
    if isinstance(split, tuple):
        return tuple(Multi30k(root, item, language_pair) for item in split)
    if split not in _PREFIX:
        raise ValueError(f"Unknown Multi30k split: {split!r}")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    src, tgt = (
        _read_language(root, _PREFIX[split], language)
        for language in language_pair
    )
    return list(zip(src, tgt, strict=True))
