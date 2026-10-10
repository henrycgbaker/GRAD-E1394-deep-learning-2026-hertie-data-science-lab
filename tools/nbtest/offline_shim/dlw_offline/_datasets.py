"""Fake `datasets.load_dataset` for hub datasets (local file builders pass through)."""
from __future__ import annotations

import os
import re

from . import log
from . import _synth as S
from . import registry as R

MARKER = "DLW_OFFLINE synthetic dataset"


def _schema(path: str, name: str | None) -> tuple[str, dict]:
    tail = path.rstrip("/").split("/")[-1]
    keys = []
    if name:
        keys += [f"{path}/{name}", f"{tail}/{name}"]
    keys += [path, tail]
    for k in keys:
        if k in R.DATASET_SCHEMAS:
            return k, R.DATASET_SCHEMAS[k]
    return "<default>", R.DEFAULT_SCHEMA


def _label_names(spec: str) -> list[str]:
    body = spec.split(":", 1)[1]
    if body.isdigit():
        return [f"class_{i}" for i in range(int(body))]
    return body.split(",")


def _features(columns: dict):
    import datasets as D

    feats = {}
    for col, kind in columns.items():
        if kind.startswith("label:"):
            feats[col] = D.ClassLabel(names=_label_names(kind))
        elif kind.startswith("tags:"):
            feats[col] = D.Sequence(D.ClassLabel(names=_label_names(kind)))
        elif kind == "tokens":
            feats[col] = D.Sequence(D.Value("string"))
        elif kind == "float":
            feats[col] = D.Value("float32")
        elif kind == "int_id":
            feats[col] = D.Value("int32")
        elif kind.startswith("image:"):
            feats[col] = D.Image()
        elif kind == "answers":
            feats[col] = D.Sequence({"text": D.Value("string"), "answer_start": D.Value("int32")})
        elif kind.startswith("translation:"):
            feats[col] = D.Translation(languages=kind.split(":", 1)[1].split("-"))
        else:
            feats[col] = D.Value("string")
    return D.Features(feats)


def _rows(key: str, split: str, columns: dict, n: int) -> dict:
    import numpy as np
    from PIL import Image

    r = S.rng("ds", key, split)
    label_cols = [c for c, k in columns.items() if k.startswith("label:")]
    main_label = label_cols[0] if label_cols else None
    n_main = len(_label_names(columns[main_label])) if main_label else 2
    data = {c: [] for c in columns}
    for i in range(n):
        lab = i % n_main
        row = {}
        for col, kind in columns.items():
            if kind.startswith("label:"):
                v = lab if col == main_label else r.randrange(len(_label_names(kind)))
            elif kind in ("text", "short_text", "long_text"):
                cond = lab if main_label else None
                if kind == "short_text":
                    v = S.sentence(r, n_words=r.randint(4, 10), label=cond, n_labels=n_main)
                elif kind == "long_text":
                    v = S.paragraph(r, n_sent=r.randint(3, 8), label=cond, n_labels=n_main)
                else:
                    v = S.sentence(r, label=cond, n_labels=n_main)
            elif kind == "summary":
                v = S.sentence(r, n_words=r.randint(6, 14))
            elif kind == "title":
                v = S.sentence(r, n_words=r.randint(3, 6)).rstrip(".")
            elif kind == "id":
                v = f"{key}-{split}-{i:05d}"
            elif kind == "int_id":
                v = i
            elif kind == "float":
                v = round(r.uniform(0, 5), 3)
            elif kind == "tokens":
                v = S.sentence(r, n_words=r.randint(5, 14)).rstrip(".").split()
            elif kind.startswith("tags:"):
                v = None  # filled below, aligned with tokens
            elif kind.startswith("image:"):
                h, w, c = (int(x) for x in kind.split(":", 1)[1].split("x"))
                rs = np.random.default_rng(r.randrange(2**32))
                arr = (rs.random((h, w, c)) * 120 + lab * (120 // max(1, n_main - 1))).clip(0, 255).astype("uint8")
                v = Image.fromarray(arr[..., 0] if c == 1 else arr)
            elif kind == "answers":
                v = None  # filled below from the context
            elif kind.startswith("translation:"):
                src, tgt = kind.split(":", 1)[1].split("-")
                s = S.sentence(r, n_words=r.randint(4, 12))
                v = {src: s, tgt: " ".join(w[::-1] for w in s.rstrip(".").split()) + "."}
            else:
                v = S.sentence(r)
            row[col] = v
        toks = next((row[c] for c, k in columns.items() if k == "tokens"), None)
        for col, kind in columns.items():
            if kind.startswith("tags:"):
                nt = len(_label_names(kind))
                row[col] = [r.randrange(nt) for _ in (toks or [])]
            elif kind == "answers":
                ctx = next((row[c] for c in ("context", "text", "long_text") if c in row and isinstance(row[c], str)), "")
                words = ctx.split()
                ans = words[r.randrange(len(words))] if words else "answer"
                row[col] = {"text": [ans], "answer_start": [max(0, ctx.find(ans))]}
        for c in columns:
            data[c].append(row[c])
    return data


def _build(path: str, name: str | None):
    import datasets as D

    key, schema = _schema(path, name)
    columns = schema["columns"]
    splits = schema.get("splits", R.DEFAULT_SPLITS)
    feats = _features(columns)
    out = {}
    for sp in splits:
        info = D.DatasetInfo(description=f"{MARKER} for {path!r}" + (f"/{name!r}" if name else ""),
                             features=feats)
        out[sp] = D.Dataset.from_dict(_rows(key, sp, columns, R.ROWS_PER_SPLIT), features=feats, info=info)
    return D.DatasetDict(out), key


_SPLIT_RE = re.compile(r"^\s*([\w.\-]+)\s*(?:\[\s*(-?\d*)\s*(%?)\s*:\s*(-?\d*)\s*(%?)\s*\])?\s*$")


def _select_split(dd, split: str):
    import datasets as D

    parts = []
    for piece in split.split("+"):
        m = _SPLIT_RE.match(piece)
        if not m:
            raise ValueError(f"[DLW_OFFLINE] cannot parse split {split!r}")
        sname, a, ap, b, bp = m.groups()
        if sname not in dd:
            raise ValueError(f'Unknown split "{sname}". Should be one of {list(dd.keys())}.')
        ds = dd[sname]
        n = len(ds)

        def idx(v, pct, default):
            if v in ("", None):
                return default
            v = int(v)
            if pct:
                v = round(n * v / 100)
            return v if v >= 0 else n + v

        if m.group(2) is not None or m.group(4) is not None:
            lo, hi = idx(a, ap, 0), idx(b, bp, n)
            if hi - lo < 8:  # percent slices of a 64-row fake would be empty: keep a few rows
                hi = min(n, lo + 8)
                lo = max(0, hi - 8)
            ds = ds.select(range(lo, hi))
        parts.append(ds)
    return parts[0] if len(parts) == 1 else D.concatenate_datasets(parts)


def patch_datasets(mod) -> None:
    import datasets.load as L

    real_load = L.load_dataset

    def load_dataset(path, name=None, data_dir=None, data_files=None, split=None, *args,
                     streaming=False, **kwargs):
        p = os.fspath(path) if isinstance(path, os.PathLike) else path
        if p in R.LOCAL_BUILDERS or os.path.exists(p) or data_files is not None:
            return real_load(path, name, data_dir, data_files, split, *args, streaming=streaming, **kwargs)
        name = name or kwargs.pop("config_name", None)
        dd, key = _build(p, name)
        log(f"faked datasets.load_dataset({p!r}" + (f", {name!r}" if name else "")
            + f") -> schema {key!r}, splits {list(dd.keys())}, {R.ROWS_PER_SPLIT} rows each")
        if split is None:
            res = dd
        elif isinstance(split, (list, tuple)):
            res = [_select_split(dd, str(s)) for s in split]
        else:
            res = _select_split(dd, str(split))
        if streaming:
            if isinstance(res, list):
                res = [d.to_iterable_dataset() for d in res]
            elif isinstance(res, mod.DatasetDict):
                res = mod.IterableDatasetDict({k: v.to_iterable_dataset() for k, v in res.items()})
            else:
                res = res.to_iterable_dataset()
        return res

    def get_dataset_config_names(path, *a, **k):
        tail = str(path).rstrip("/").split("/")[-1]
        names = sorted({key.split("/", 1)[1] for key in R.DATASET_SCHEMAS
                        if "/" in key and key.split("/", 1)[0] in (path, tail)})
        return names or ["default"]

    def get_dataset_split_names(path, config_name=None, *a, **k):
        return list(_schema(str(path), config_name)[1].get("splits", R.DEFAULT_SPLITS))

    for target in (mod, L):
        target.load_dataset = load_dataset
        target.get_dataset_config_names = get_dataset_config_names
        target.get_dataset_split_names = get_dataset_split_names
    try:
        import datasets.inspect as I

        I.get_dataset_config_names = get_dataset_config_names
        I.get_dataset_split_names = get_dataset_split_names
    except Exception:
        pass

    # Notebooks often do ds.shuffle(seed).select(range(2000)) on real data;
    # on a 64-row fake, wrap indices around instead of raising IndexError.
    Dataset = mod.Dataset
    orig_select = Dataset.select

    def select(self, indices, *args, **kwargs):
        try:
            fake = MARKER in (self.info.description or "")
        except Exception:
            fake = False
        n = len(self)
        if fake and n:
            idx = list(indices)
            if idx and (max(idx) >= n or min(idx) < -n):
                indices = [i % n for i in idx]
        return orig_select(self, indices, *args, **kwargs)

    Dataset.select = select
