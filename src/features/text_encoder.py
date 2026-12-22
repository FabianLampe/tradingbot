"""Turns headlines into numbers on the GPU, with a persistent cache.

For every distinct headline we keep

  tone : P(positive), P(negative), P(neutral) from FinBERT, a language model
         fine-tuned on financial news. It was trained before 2020 and only
         judges the wording, so it cannot "remember" later stock moves.
  emb  : a 384-dimensional sentence embedding (bge-small). The return model
         learns from it which *kinds* of news were followed by which moves.

Headlines are keyed by a hash of their normalised text, so nothing is ever
scored twice: neither syndicated copies nor yesterday's news in today's run.
"""
from __future__ import annotations

import hashlib
import re
import zipfile
from pathlib import Path

import numpy as np

from config import NEWS_DIR
from src import machine

FINBERT = "ProsusAI/finbert"
EMBEDDER = "BAAI/bge-small-en-v1.5"
EMB_DIM = 384
CACHE_DIR = NEWS_DIR / "encoded"

_WS = re.compile(r"\s+")


def normalise(text: str) -> str:
    return _WS.sub(" ", str(text or "")).strip()


def text_key(text: str) -> int:
    """Stable 63-bit key of a headline (case and spacing do not matter)."""
    digest = hashlib.blake2b(normalise(text).lower().encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") >> 1


def text_keys(texts) -> np.ndarray:
    return np.fromiter((text_key(t) for t in texts), dtype=np.int64, count=len(texts))


def _on_disk(path: Path, name: str) -> np.ndarray:
    """One array of a file written by np.savez, without loading it: Windows fetches the parts that are looked at."""
    with zipfile.ZipFile(path) as z:
        entry = z.getinfo(name + ".npy")
        with z.open(entry) as f:
            np.lib.format.read_magic(f)
            shape, _, dtype = np.lib.format.read_array_header_1_0(f)
            head = f.tell()
    with path.open("rb") as f:
        f.seek(entry.header_offset + 26)                 # here stand the lengths of the name and of the extra field
        start = entry.header_offset + 30 + sum(np.frombuffer(f.read(4), "<u2").tolist()) + head
    return np.memmap(path, dtype, "r", start, shape)


class EncodedStore:
    """Read-only view over all cached shards, looked up by text key. The meaning vectors of all
    headlines take 2 GB: they stay on disk, vectors() fetches the ones asked for."""

    def __init__(self, cache_dir: Path = CACHE_DIR):
        shards = sorted(cache_dir.glob("shard_*.npz"))
        keys, tone = [np.empty(0, np.int64)], [np.empty((0, 3), np.float16)]
        for s in shards:
            with np.load(s) as part:
                keys.append(part["keys"])
                tone.append(part["tone"])
        self.emb = [_on_disk(s, "emb") for s in shards]
        self.first = np.cumsum([len(k) for k in keys])   # number of headlines before each shard
        keys = np.concatenate(keys)
        self.row = np.argsort(keys, kind="stable")
        self.keys = keys[self.row]
        self.tone = np.concatenate(tone)[self.row]

    def __len__(self) -> int:
        return len(self.keys)

    def locate(self, keys: np.ndarray) -> np.ndarray:
        """Row index per key, -1 where the headline was never encoded."""
        if not len(self.keys):
            return np.full(len(keys), -1, np.int64)
        pos = np.searchsorted(self.keys, keys).clip(max=len(self.keys) - 1)
        return np.where(self.keys[pos] == keys, pos, -1)

    def vectors(self, pos: np.ndarray) -> np.ndarray:
        """Meaning vectors [n, EMB_DIM] of the headlines at `pos` (from locate)."""
        out = np.empty((len(pos), EMB_DIM), np.float16)
        row = self.row[pos]
        order = np.argsort(row, kind="stable")           # from the front to the back of each file
        cut = np.searchsorted(row[order], self.first)
        for emb, first, a, b in zip(self.emb, self.first, cut, [*cut[1:], len(pos)]):
            out[order[a:b]] = emb[row[order[a:b]] - first]
        return out


def _batches(lengths: np.ndarray, max_tokens: int, max_items: int):
    """Length-sorted batches with a roughly constant token budget."""
    order = np.argsort(lengths, kind="stable")
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and j - i < max_items:
            if (j - i + 1) * max(int(lengths[order[j]]), 8) > max_tokens:
                break
            j += 1
        j = max(j, i + 1)
        yield order[i:j]
        i = j


class HeadlineEncoder:
    """Loads both models once and encodes lists of headlines."""

    def __init__(self, device: str | None = None):
        import torch
        from transformers import (AutoModel, AutoModelForSequenceClassification,
                                  AutoTokenizer)
        self.torch = torch
        self.device = device or machine.device()
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tok_f = AutoTokenizer.from_pretrained(FINBERT)
        self.finbert = AutoModelForSequenceClassification.from_pretrained(
            FINBERT, dtype=dtype).to(self.device).eval()
        self.tok_e = AutoTokenizer.from_pretrained(EMBEDDER)
        self.embedder = AutoModel.from_pretrained(EMBEDDER, dtype=dtype).to(self.device).eval()
        names = {v.lower(): int(k) for k, v in self.finbert.config.id2label.items()}
        self.order = [names["positive"], names["negative"], names["neutral"]]

    def _run(self, tok, texts, forward, width: int, max_len: int, max_tokens: int) -> np.ndarray:
        torch = self.torch
        enc = tok(texts, truncation=True, max_length=max_len, padding=False,
                  return_attention_mask=False, return_token_type_ids=False)["input_ids"]
        lengths = np.fromiter((len(x) for x in enc), dtype=np.int64, count=len(enc))
        out = np.zeros((len(texts), width), dtype=np.float16)
        pad = tok.pad_token_id or 0
        with torch.inference_mode():
            for idx in _batches(lengths, max_tokens, 1024):
                n = int(lengths[idx].max())
                ids = np.full((len(idx), n), pad, dtype=np.int64)
                mask = np.zeros((len(idx), n), dtype=np.int64)
                for r, i in enumerate(idx):
                    ids[r, :lengths[i]] = enc[i]
                    mask[r, :lengths[i]] = 1
                ids_t = torch.from_numpy(ids).to(self.device, non_blocking=True)
                mask_t = torch.from_numpy(mask).to(self.device, non_blocking=True)
                out[idx] = forward(ids_t, mask_t).float().cpu().numpy().astype(np.float16)
        return out

    def encode(self, texts: list[str], max_len: int = 96) -> tuple[np.ndarray, np.ndarray]:
        """Returns (tone [n,3], embedding [n,384]) as float16."""
        torch = self.torch
        texts = [normalise(t) or "-" for t in texts]
        budget = 24_576 if self.device == "cuda" else 2_048
        tone = self._run(
            self.tok_f, texts,
            lambda i, m: torch.softmax(self.finbert(input_ids=i, attention_mask=m).logits.float(),
                                       dim=-1)[:, self.order],
            3, max_len, budget)
        emb = self._run(
            self.tok_e, texts,
            lambda i, m: torch.nn.functional.normalize(
                self.embedder(input_ids=i, attention_mask=m).last_hidden_state[:, 0].float(), dim=-1),
            EMB_DIM, max_len, budget)
        return tone, emb


def encode_missing(texts, shard_size: int = 200_000, progress: bool = True,
                   cache_dir: Path = CACHE_DIR) -> int:
    """Encode every headline that is not cached yet. Returns how many were new."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    uniq: dict[int, str] = {}
    for t in texts:
        t = normalise(t)
        if t:
            uniq.setdefault(text_key(t), t)
    if not uniq:
        return 0
    keys = np.fromiter(uniq.keys(), dtype=np.int64, count=len(uniq))
    known = [np.load(s)["keys"] for s in sorted(cache_dir.glob("shard_*.npz"))]
    if known:
        keep = ~np.isin(keys, np.concatenate(known))
        keys = keys[keep]
    if not len(keys):
        return 0
    enc = HeadlineEncoder()
    existing = sorted(cache_dir.glob("shard_*.npz"))
    nxt = int(existing[-1].stem.split("_")[1]) + 1 if existing else 0
    for s in range(0, len(keys), shard_size):
        k = keys[s:s + shard_size]
        tone, emb = enc.encode([uniq[int(x)] for x in k])
        tmp = cache_dir / f"tmp_{nxt:04d}.npz"
        np.savez(tmp, keys=k, tone=tone, emb=emb)
        tmp.rename(cache_dir / f"shard_{nxt:04d}.npz")
        nxt += 1
        if progress:
            print(f"  Schlagzeilen ausgewertet: {min(s + shard_size, len(keys)):,}/{len(keys):,}",
                  flush=True)
    return len(keys)
