"""Fake `evaluate.load` with small local implementations returning the real keys."""
from __future__ import annotations

import math
from collections import Counter

from . import log


def _np(x):
    import numpy as np

    return np.asarray(x)


# ---------------- classification ----------------
def _accuracy(predictions, references, normalize=True, sample_weight=None, **_):
    from sklearn.metrics import accuracy_score

    return {"accuracy": float(accuracy_score(references, predictions, normalize=normalize, sample_weight=sample_weight))}


def _prf(fn_name):
    def f(predictions, references, labels=None, pos_label=1, average="binary", sample_weight=None,
          zero_division="warn", **_):
        import sklearn.metrics as M

        fn = getattr(M, f"{fn_name}_score")
        v = fn(references, predictions, labels=labels, pos_label=pos_label, average=average,
               sample_weight=sample_weight, zero_division=0 if zero_division == "warn" else zero_division)
        return {fn_name: v.tolist() if hasattr(v, "tolist") and getattr(v, "ndim", 0) else float(v)}

    return f


def _mcc(predictions, references, sample_weight=None, **_):
    from sklearn.metrics import matthews_corrcoef

    return {"matthews_correlation": float(matthews_corrcoef(references, predictions, sample_weight=sample_weight))}


def _mse(predictions, references, squared=True, **_):
    p, r = _np(predictions).astype(float), _np(references).astype(float)
    v = float(((p - r) ** 2).mean())
    return {"mse": v if squared else math.sqrt(v)}


def _mae(predictions, references, **_):
    return {"mae": float(abs(_np(predictions).astype(float) - _np(references).astype(float)).mean())}


def _exact_match(predictions, references, ignore_case=False, **_):
    p = [s.lower() if ignore_case else s for s in predictions]
    r = [s.lower() if ignore_case else s for s in references]
    return {"exact_match": float(sum(a.strip() == b.strip() for a, b in zip(p, r)) / max(1, len(p)))}


# ---------------- generation ----------------
def _toks(s):
    return str(s).lower().replace(".", " .").replace(",", " ,").split()


def _ref_list(references):
    return [r if isinstance(r, (list, tuple)) else [r] for r in references]


def _ngrams(t, n):
    return Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1))


def _bleu_stats(predictions, references, max_order=4):
    refs = _ref_list(references)
    matches, possible = [0] * max_order, [0] * max_order
    hyp_len = ref_len = 0
    for p, rs in zip(predictions, refs):
        pt = _toks(p)
        rts = [_toks(r) for r in rs]
        hyp_len += len(pt)
        ref_len += min((abs(len(r) - len(pt)), len(r)) for r in rts)[1]
        for n in range(1, max_order + 1):
            pc = _ngrams(pt, n)
            mx = Counter()
            for rt in rts:
                mx |= _ngrams(rt, n)
            matches[n - 1] += sum((pc & mx).values())
            possible[n - 1] += max(0, len(pt) - n + 1)
    precisions = [(m / p) if p else 0.0 for m, p in zip(matches, possible)]
    if min(precisions) > 0:
        geo = math.exp(sum(math.log(p) for p in precisions) / max_order)
    else:
        geo = 0.0
    ratio = hyp_len / ref_len if ref_len else 0.0
    bp = 1.0 if ratio > 1.0 else (math.exp(1 - 1 / ratio) if ratio > 0 else 0.0)
    return geo * bp, precisions, bp, ratio, hyp_len, ref_len, matches, possible


def _bleu(predictions, references, max_order=4, smooth=False, **_):
    b, prec, bp, ratio, hl, rl, *_rest = _bleu_stats(predictions, references, max_order)
    return {"bleu": b, "precisions": prec, "brevity_penalty": bp, "length_ratio": ratio,
            "translation_length": hl, "reference_length": rl}


def _sacrebleu(predictions, references, **_):
    b, prec, bp, ratio, hl, rl, matches, possible = _bleu_stats(predictions, references)
    return {"score": 100 * b, "counts": matches, "totals": possible,
            "precisions": [100 * p for p in prec], "bp": bp, "sys_len": hl, "ref_len": rl}


def _lcs(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def _f(m, p, r):
    pr = m / p if p else 0.0
    rc = m / r if r else 0.0
    return 2 * pr * rc / (pr + rc) if pr + rc else 0.0


def _rouge(predictions, references, rouge_types=None, use_aggregator=True, use_stemmer=False, **_):
    types = rouge_types or ["rouge1", "rouge2", "rougeL", "rougeLsum"]
    refs = [r[0] if isinstance(r, (list, tuple)) else r for r in references]
    per = {t: [] for t in types}
    for p, r in zip(predictions, refs):
        pt, rt = _toks(p), _toks(r)
        for t in types:
            if t.startswith("rougeL"):
                per[t].append(_f(_lcs(pt, rt), len(pt), len(rt)))
            else:
                n = int(t[5:])
                per[t].append(_f(sum((_ngrams(pt, n) & _ngrams(rt, n)).values()),
                                 max(0, len(pt) - n + 1), max(0, len(rt) - n + 1)))
    if use_aggregator:
        return {t: (sum(v) / len(v) if v else 0.0) for t, v in per.items()}
    return per


def _meteor(predictions, references, **_):
    return {"meteor": _rouge(predictions, references, rouge_types=["rouge1"])["rouge1"]}


def _bertscore(predictions, references, lang=None, model_type=None, **_):
    scores = _rouge(predictions, references, rouge_types=["rouge1"], use_aggregator=False)["rouge1"]
    return {"precision": scores, "recall": scores, "f1": scores, "hashcode": "dlw-offline-fake"}


def _perplexity(predictions, model_id=None, **_):
    import random

    r = random.Random("ppl")
    ppl = [r.uniform(20, 200) for _ in predictions]
    return {"perplexities": ppl, "mean_perplexity": sum(ppl) / max(1, len(ppl))}


def _squad(predictions, references, **_):
    em = f1 = 0.0
    for p, r in zip(predictions, references):
        pt = str(p.get("prediction_text", ""))
        golds = r.get("answers", {}).get("text", []) or [""]
        em += max(float(pt.strip().lower() == g.strip().lower()) for g in golds)
        f1 += max(_f(sum((Counter(_toks(pt)) & Counter(_toks(g))).values()), len(_toks(pt)), len(_toks(g))) for g in golds)
    n = max(1, len(predictions))
    return {"exact_match": 100 * em / n, "f1": 100 * f1 / n}


def _seqeval(predictions, references, **_):
    flat_p = [t for s in predictions for t in s]
    flat_r = [t for s in references for t in s]
    acc = sum(a == b for a, b in zip(flat_p, flat_r)) / max(1, len(flat_r))
    ents = sorted({t.split("-", 1)[1] for t in flat_r + flat_p if "-" in t})
    out = {e: {"precision": acc, "recall": acc, "f1": acc, "number": 1} for e in ents}
    out.update({"overall_precision": acc, "overall_recall": acc, "overall_f1": acc, "overall_accuracy": acc})
    return out


METRICS = {
    "accuracy": _accuracy, "f1": _prf("f1"), "precision": _prf("precision"), "recall": _prf("recall"),
    "matthews_correlation": _mcc, "mse": _mse, "mae": _mae, "exact_match": _exact_match,
    "bleu": _bleu, "sacrebleu": _sacrebleu, "rouge": _rouge, "meteor": _meteor, "bertscore": _bertscore,
    "perplexity": _perplexity, "squad": _squad, "seqeval": _seqeval,
}


class FakeMetric:
    """Mimics evaluate.EvaluationModule: compute / add / add_batch."""

    def __init__(self, name, fn, config_name=None):
        self.name = name
        self._fn = fn
        self.config_name = config_name
        self._preds, self._refs = [], []

    def add(self, *, prediction=None, reference=None, **kwargs):
        self._preds.append(prediction)
        self._refs.append(reference)

    def add_batch(self, *, predictions=None, references=None, **kwargs):
        self._preds.extend(list(predictions))
        self._refs.extend(list(references))

    def compute(self, *, predictions=None, references=None, **kwargs):
        if predictions is None:
            predictions, references = self._preds, self._refs
            self._preds, self._refs = [], []
        predictions = list(predictions) if not isinstance(predictions, list) else predictions
        if references is not None and not isinstance(references, list):
            references = list(references)
        if self.name == "perplexity":
            return self._fn(predictions, **kwargs)
        return self._fn(predictions, references, **kwargs)

    def __repr__(self):
        return f"FakeMetric(name={self.name!r}) [DLW_OFFLINE]"


class FakeCombined:
    def __init__(self, metrics):
        self.metrics = metrics

    def add_batch(self, **kw):
        for m in self.metrics:
            m.add_batch(**kw)

    def add(self, **kw):
        for m in self.metrics:
            m.add(**kw)

    def compute(self, **kw):
        out = {}
        for m in self.metrics:
            out.update(m.compute(**kw))
        return out


_GLUE_METRIC = {"sst2": ["accuracy"], "mrpc": ["accuracy", "f1"], "qqp": ["accuracy", "f1"],
                "cola": ["matthews_correlation"], "mnli": ["accuracy"], "qnli": ["accuracy"],
                "rte": ["accuracy"], "wnli": ["accuracy"]}


def fake_load(path, config_name=None, *args, **kwargs):
    name = str(path).rstrip("/").split("/")[-1]
    if name == "glue":
        log(f"faked evaluate.load('glue', {config_name!r})")
        return FakeCombined([FakeMetric(m, METRICS[m]) for m in _GLUE_METRIC.get(config_name, ["accuracy"])])
    if name not in METRICS:
        from . import DLWOfflineNetworkError

        msg = (f"no offline fake for evaluate.load({path!r}); add one to METRICS in "
               f"tools/nbtest/offline_shim/dlw_offline/_evaluate.py")
        log(msg)
        raise DLWOfflineNetworkError(f"[DLW_OFFLINE] {msg}")
    log(f"faked evaluate.load({path!r}) (local re-implementation, values approximate)")
    return FakeMetric(name, METRICS[name], config_name)


def patch_evaluate(mod) -> None:
    def combine(evaluations, force_prefix=False):
        ms = [fake_load(e) if isinstance(e, str) else e for e in evaluations]
        return FakeCombined(ms)

    mod.load = fake_load
    mod.combine = combine
    try:
        import evaluate.loading as L

        L.load = fake_load
    except Exception:
        pass
