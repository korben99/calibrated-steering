"""Extracting concept directions from minimal prompt pairs.

The principle: two prompts **identical but for one proposition**, so the difference in
activations encodes only what differs. This is the central precaution — a "prompt versus
no prompt" contrast produces a vector that mixes the target concept with length, register,
and everything else the prompt adds.

Three controls are provided, each born from a measurement that looked good and wasn't:

  held-out separability   Fitting and testing on the same pairs gives 100% separation all
                          the way down to layer 0, before any concept is formed. That is a
                          tautology, not a measurement.
  cosine matrix           Two "distinct" concepts can share most of their direction.
                          Without it you believe you are manipulating one concept while
                          manipulating another.
  split-half reliability  The direction from the first half of the queries against the one
                          from the second half. Low means the direction is mostly the noise
                          of the particular queries.

Doses are fractions of the median residual norm at the layer (`norms`), measured under the
neutral prompt (the base without the concept sentence). The residual norm differs by a
factor of ten or more between models and between layers of one model; a fraction of it is
the unit that carries over. A dose in multiples of the concept's own displacement does
not: that displacement depends on how much of the prompt the sentence is, and on a long
system prompt it can be small enough that a dose which is clean and effective reads as
ten times "the natural amplitude".
"""

from __future__ import annotations

import itertools
import json
import statistics
from pathlib import Path

import numpy as np

from .prompts import chat_prompt, compose
from .tap import ResidualTap

DEFAULT_DOSES = (0.08, 0.12, 0.16, 0.24)


def states(model, tok, tap: ResidualTap, system: str, texts: list[str]) -> np.ndarray:
    """Residual state at the last position of each text, at every layer: (n, L, d) float32.

    Always a full forward pass per text. A shared-prefix cache would be faster, but on
    hybrid or bf16 models it does not reproduce the full pass, and the error lands directly
    in the direction.
    """
    import mlx.core as mx
    out = []
    for u in texts:
        h = tap.last_hidden(model, tok, chat_prompt(tok, system, u))
        out.append(np.stack([np.array(h[i].astype(mx.float32)) for i in sorted(h)]))
        mx.clear_cache()
    return np.stack(out)


def direction(model, tok, tap: ResidualTap, base: str, positive: str, negative: str,
              queries: list[str]) -> dict[str, np.ndarray]:
    """Mean difference of the two branches of a minimal pair, at every layer (L, d), and the
    same mean on each half of the queries (`a`, `b`) for the split-half reliability."""
    diff = (states(model, tok, tap, compose(base, positive), queries)
            - states(model, tok, tap, compose(base, negative), queries))
    m = len(queries) // 2
    return {"mean": diff.mean(0), "a": diff[:m].mean(0), "b": diff[m:].mean(0)}


def norms(model, tok, tap: ResidualTap, base: str, texts: list[str]) -> list[float]:
    """Median ‖h‖ at the last position per layer, under the neutral prompt: the dose unit."""
    h = states(model, tok, tap, compose(base, None), texts)
    return np.median(np.linalg.norm(h, axis=-1), axis=0).tolist()


def separability(model, tok, tap: ResidualTap, base: str, positive: str, negative: str,
                 test_queries: list[str], dirs: np.ndarray) -> list[float]:
    """Per layer, fraction of **held-out** queries where the projection on the direction
    ranks the positive branch above the negative one. 0.5 means no separation at all.

    The depth profile is more informative than the peak value: strong separability as
    early as layer 0 means the contrast is readable in the token embeddings themselves,
    so it is lexical rather than conceptual.
    """
    diff = (states(model, tok, tap, compose(base, positive), test_queries)
            - states(model, tok, tap, compose(base, negative), test_queries))
    return ((diff * dirs[None]).sum(-1) > 0).mean(0).tolist()


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def extract_all(model, tok, spec: dict, layer: int, norm_texts: list[str],
                heldout: list[str] | None = None) -> dict:
    """One direction per concept at every layer, the combined vectors, the dose unit, and
    the whole-set diagnostics read at `layer`.

    `norm_texts`: the texts the vector will be measured on (the screening items, when the
    spec has them), so the dose unit is the norm of the states it is added to.
    """
    base = spec["base_prompt"]
    fit = spec["queries"]
    concepts = spec["concepts"]
    with ResidualTap(model) as tap:
        tap.selftest(model, tok)
        nrm = norms(model, tok, tap, base, norm_texts)
        per, seps = {}, {}
        for c in concepts:
            per[c["id"]] = direction(model, tok, tap, base, c["positive"], c["negative"], fit)
            v = per[c["id"]]["mean"]
            if heldout:
                seps[c["id"]] = separability(model, tok, tap, base, c["positive"],
                                             c["negative"], heldout, v)
            amp = float(np.linalg.norm(v[layer]))
            print(f"  {c['id']:<24} amplitude {amp:.4f} ({amp / nrm[layer]:.1%} of ‖h‖)  "
                  f"split-half {_cos(per[c['id']]['a'][layer], per[c['id']]['b'][layer]):.3f}"
                  + (f"  separability {seps[c['id']][layer]:.3f}" if heldout else ""),
                  flush=True)

    ids = [c["id"] for c in concepts]
    # Combined vector: plain mean of the raw differences, so each pair weighs by how far it
    # moves the state. This is the vector the dose and the effect were measured with; a mean
    # of unit directions is a different vector, close but not equal.
    groups = {"combined": ids}
    for c in concepts:
        if c.get("block"):
            groups.setdefault(c["block"], []).append(c["id"])
    combined = {g: np.mean([per[i]["mean"] for i in m], axis=0).astype(np.float32)
                for g, m in groups.items()}

    U = np.stack([per[i]["mean"][layer] / np.linalg.norm(per[i]["mean"][layer]) for i in ids])
    cos = {a: {b: round(float(U[x] @ U[y]), 3) for y, b in enumerate(ids)}
           for x, a in enumerate(ids)}
    off = [cos[a][b] for a, b in itertools.combinations(ids, 2)] or [1.0]
    S = np.linalg.svd(U, compute_uv=False)
    share = np.cumsum(S ** 2) / (S ** 2).sum()
    rank = int(np.searchsorted(share, 0.90) + 1)

    return {
        "layer": layer, "ids": ids, "per_concept": per, "combined": combined, "norms": nrm,
        "report": {
            "layer": layer, "n_queries": len(fit), "n_heldout": len(heldout or []),
            "n_norm_texts": len(norm_texts), "median_norm_at_layer": nrm[layer],
            "amplitude": {i: float(np.linalg.norm(per[i]["mean"][layer])) for i in ids},
            "amplitude_fraction_of_norm": {
                i: float(np.linalg.norm(per[i]["mean"][layer]) / nrm[layer]) for i in ids},
            "split_half": {i: _cos(per[i]["a"][layer], per[i]["b"][layer]) for i in ids},
            "separability": {i: s[layer] for i, s in seps.items()},
            "separability_by_layer": seps,
            "cosine": cos,
            "cosine_off_diagonal": {
                "mean": round(statistics.fmean(off), 3),
                "max": round(max(off), 3), "min": round(min(off), 3)},
            "singular_values": [round(float(x), 3) for x in S],
            "effective_rank_90pct": rank,
            "groups": groups,
            "combined_amplitude_fraction_of_norm": {
                g: float(np.linalg.norm(v[layer]) / nrm[layer]) for g, v in combined.items()},
            "doses_to_screen": list(DEFAULT_DOSES),
        },
    }


def save(result: dict, out_dir: Path) -> None:
    """Write the combined vectors (float32, every layer, raw: the norm is a diagnostic), the
    per-concept differences, the dose unit and the diagnostics report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for g, v in result["combined"].items():
        np.save(out_dir / f"{g}.npy", v)
    np.savez(out_dir / "per_concept.npz",
             **{i: result["per_concept"][i]["mean"] for i in result["ids"]})
    (out_dir / "norms.json").write_text(json.dumps(
        {"median_norm": result["norms"], "unit": "median ‖h‖ at the last position, "
         "neutral prompt"}, indent=1), encoding="utf-8")
    (out_dir / "report.json").write_text(
        json.dumps(result["report"], ensure_ascii=False, indent=1), encoding="utf-8")
