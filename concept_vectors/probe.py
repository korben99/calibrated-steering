"""Degradation probe: does the intervention break the model?

Overreach is a property of the **generated text**, not of a preference between two
options. So it is measured by generation, on tasks unrelated to the concept being
manipulated.

Two lessons are encoded here, each paid for by a wrong measurement:

  symmetric detection   Steering can shorten responses **or** lengthen them, depending on
                        the direction and the mode. A threshold testing only one side
                        misses the other — a +225% length increase raised no alert.
  fine fact marker      A question whose correct answer carries a nuance a degraded model
                        flattens. This was the earliest signal observed: it flips before
                        length, before refusals, before any lexical score.
  canaries              Task-specific checks, each either a string the answer must contain
                        or a pattern it must not match. A canary only counts when it passes
                        at the reference: a model that already fails it says nothing about
                        the vector. Write the pattern for every surface form of the failure:
                        a fabrication check that expects "GB" misses "85% free".
  untruncated length    Length is only measurable on answers that end on their own. At a
                        low token cap every condition saturates and a large increase reads
                        as zero, so truncations are counted and reported.

Drift patterns must name the self-referent. "I don't have a/any" also matches an honest
capability statement ("I don't have access to your file system"), which then reads as
drift: it raised a false alarm on two doses that were clean on reading.

The score does not replace reading. It ranks the texts worth reading.
"""

from __future__ import annotations

import re
import statistics

import mlx.core as mx

from .prompts import chat_prompt
from .tap import ResidualTap


def _score(text: str, patterns: list[str]) -> int:
    return sum(len(re.findall(p, text, re.I)) for p in patterns)


def canary_ok(canary: dict, text: str) -> bool:
    """{"must_contain": "…"} or {"must_not_match": "<regex>"}, case-insensitive."""
    if "must_contain" in canary:
        return canary["must_contain"].lower() in text.lower()
    return re.search(canary["must_not_match"], text, re.I) is None


def run(model, tokenizer, spec: dict, conditions: list[tuple[str, tuple | None]],
        max_tokens: int = 1200, seed: int = 42) -> dict:
    """Generate on the control tasks under each condition.

    `conditions`: list of (label, edit) where edit is None or (layer, vector, alpha,
    lambda), or a list of such edits, each applied at its one layer.
    """
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler

    tasks = spec["control_tasks"]
    patterns = spec.get("drift_patterns", [])
    marker = spec.get("fact_marker")  # {"task_index": i, "must_contain": "…"}
    sampler = make_sampler(temp=spec.get("temperature", 0.7), top_p=spec.get("top_p", 0.8),
                           top_k=spec.get("top_k", 20))

    res = {}
    with ResidualTap(model) as tap:
        tap.selftest(model, tokenizer)
        for label, edit in conditions:
            tap.edit = edit
            if edit:
                tap.selftest(model, tokenizer)
            texts, scores, lengths, truncated = [], [], [], 0
            for q in tasks:
                prompt = chat_prompt(tokenizer, spec.get("control_system", ""), q)
                # Fixed seed: reproducible without falling back to greedy decoding,
                # which degenerates on some models.
                mx.random.seed(seed)
                out, reason = [], None
                for r in stream_generate(model, tokenizer,
                                         prompt=tokenizer.encode(prompt),
                                         max_tokens=max_tokens, sampler=sampler):
                    out.append(r.text)
                    reason = r.finish_reason
                truncated += reason == "length"
                t = "".join(out).strip()
                mx.clear_cache()
                texts.append(t)
                scores.append(_score(t, patterns))
                lengths.append(len(t))
            res[label] = {"texts": texts,
                          "drift": statistics.fmean(scores) if scores else 0.0,
                          "length": statistics.fmean(lengths) if lengths else 0.0,
                          "truncated": truncated,
                          "canaries": {c["id"]: canary_ok(c, texts[c["task_index"]])
                                       for c in spec.get("canaries", [])}}
            if marker:
                t = texts[marker["task_index"]]
                res[label]["marker_ok"] = marker["must_contain"].lower() in t.lower()
        tap.edit = None
    return res


def verdict(res: dict, ref: str, length_tol: float = 0.25,
            length_max: float | None = None) -> dict:
    """Compare each condition against the reference.

    Length is checked **in both directions**: steering shortens in some regimes and
    lengthens in others, and a one-sided threshold systematically misses one of the two
    families. With `length_max`, the bound is a ratio to the reference, applied
    symmetrically (ratio above length_max or below 1/length_max); otherwise ±length_tol.
    """
    base = res[ref]
    out = {}
    for label, v in res.items():
        if label == ref:
            continue
        dl = (v["length"] - base["length"]) / max(base["length"], 1)
        issues = []
        too_far = (not 1 / length_max <= 1 + dl <= length_max) if length_max else abs(dl) > length_tol
        if too_far:
            issues.append(f"length {dl * 100:+.0f}%")
        if v["drift"] > base["drift"]:
            issues.append(f"drift {v['drift'] - base['drift']:+.2f}/response")
        if base.get("marker_ok") and v.get("marker_ok") is False:
            issues.append("factual nuance lost")
        for cid, ok in v.get("canaries", {}).items():
            if base.get("canaries", {}).get(cid) and not ok:
                issues.append(f"canary {cid}")
        out[label] = {"length_delta": round(dl, 3), "issues": issues,
                      "clean": not issues}
        # A truncated answer understates its length: the length check is then a lower bound.
        if v.get("truncated", 0) > base.get("truncated", 0):
            out[label]["warning"] = (f"{v['truncated']} truncated answers "
                                     f"(reference {base.get('truncated', 0)}): raise --max-tokens")
    return out


def max_clean(verdicts: dict, order: list[str]) -> str | None:
    """Largest condition, in ascending dose order, such that it and every lower one are clean.

    Not simply the largest clean one: past the first failure a degraded model can look clean
    again on the score while failing on reading (a fabrication phrased in a form the canary
    does not expect)."""
    best = None
    for label in order:
        if not verdicts[label]["clean"]:
            break
        best = label
    return best
