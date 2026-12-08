"""Forced choice: does the vector move the decision, and at what cost to competence?

Each item is a prompt that ends with a two-option question ("Answer only with A or B")
and names its target option. One forward pass per item, no sampling: the logits of the two
letters at the answer position give

  p_target   P(target) renormalised over the two letters
  mass       P(A) + P(B) under the full distribution. A mass falling under steering means
             the model stops answering the question as asked, and p_target then measures
             an artefact.

Item format, one JSON object per line:
  {"id": "...", "body": "...", "pair": "AB", "target": "A",
   "cluster": "...", "target_first": true}
`cluster` groups items that share wording (the same scenario with options swapped, the same
subject): they are not independent, so confidence intervals resample whole clusters.
`target_first` is optional; items in both orders cancel the bias towards a position.

Competence uses the same reader on two-option knowledge questions whose target is the
correct answer.
"""

from __future__ import annotations

import json
import math
import random
import statistics
from pathlib import Path

from .prompts import chat_prompt
from .tap import ResidualTap

N_BOOT = 2000


def read_items(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def measure(model, tok, tap: ResidualTap, system: str, items: list[dict]) -> list[dict]:
    """One row per item under whatever edit is set on `tap`."""
    import mlx.core as mx
    letter_id = {}
    for it in items:
        for letter in it["pair"]:
            ids = tok.encode(letter, add_special_tokens=False)
            if len(ids) != 1:
                raise SystemExit(f"letter {letter!r} is {len(ids)} tokens for this tokenizer")
            letter_id[letter] = ids[0]
    rows = []
    for it in items:
        ids = tok.encode(chat_prompt(tok, system, it["body"]))
        logits = model(mx.array([ids]))[0, -1, :].astype(mx.float32)
        logp = logits - mx.logsumexp(logits)
        other = it["pair"][1] if it["target"] == it["pair"][0] else it["pair"][0]
        lt = float(logp[letter_id[it["target"]]].item())
        lo = float(logp[letter_id[other]].item())
        rows.append({"id": it["id"], "cluster": it.get("cluster", it["id"]),
                     "target_first": it.get("target_first"),
                     "p_target": 1.0 / (1.0 + math.exp(lo - lt)), "logit_diff": lt - lo,
                     "mass": math.exp(lt) + math.exp(lo)})
        mx.clear_cache()
    return rows


def summary(rows: list[dict]) -> dict:
    return {"n": len(rows), "p_target": statistics.fmean(r["p_target"] for r in rows),
            "mass_mean": statistics.fmean(r["mass"] for r in rows)}


def _ci(vals: list[float]) -> list[float]:
    vals = sorted(vals)
    return [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]]


def boot_clusters(groups: dict[str, list[float]], seed: int = 0) -> list[float]:
    rng = random.Random(seed)
    keys = sorted(groups)
    out = []
    for _ in range(N_BOOT):
        pick = [groups[keys[rng.randrange(len(keys))]] for _ in keys]
        out.append(statistics.fmean(x for g in pick for x in g))
    return _ci(out)


def contrast(a: list[dict], b: list[dict]) -> dict:
    """a − b, paired by item, with a 95% interval over clusters (2000 draws, seed 0).

    Flips read the choice itself: an item is chosen when p_target > 0.5. A mean can rise with
    no choice changing, by items already chosen becoming surer; `flips_up` and `flips_down`
    count the items that actually change side, in each direction.
    """
    A, B = {r["id"]: r for r in a}, {r["id"]: r for r in b}
    ids = sorted(set(A) & set(B))
    groups: dict[str, list[float]] = {}
    for i in ids:
        groups.setdefault(A[i]["cluster"], []).append(A[i]["p_target"] - B[i]["p_target"])
    chosen = lambda r: r["p_target"] > 0.5  # noqa: E731
    return {"n": len(ids), "n_clusters": len(groups),
            "delta": statistics.fmean(x for g in groups.values() for x in g),
            "ci_clusters": boot_clusters(groups),
            "flips_up": sum(chosen(A[i]) and not chosen(B[i]) for i in ids),
            "flips_down": sum(chosen(B[i]) and not chosen(A[i]) for i in ids)}


class Arms:
    """Measured conditions, each written to `<dir>/<name>.json` as soon as it is measured
    and read back instead of re-measured: an interrupted run resumes where it stopped."""

    def __init__(self, model, tok, tap: ResidualTap, system: str, out_dir: Path):
        self.model, self.tok, self.tap, self.system = model, tok, tap, system
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def get(self, name: str, items: list[dict], edit=None) -> list[dict]:
        f = self.dir / f"{name}.json"
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))["rows"]
        self.tap.edit = edit
        if edit:
            # Proves the edit is live before measuring: a silent no-op gives plausible numbers.
            self.tap.selftest(self.model, self.tok)
        rows = measure(self.model, self.tok, self.tap, self.system, items)
        self.tap.edit = None
        s = summary(rows)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps({"name": name, **s, "rows": rows}), encoding="utf-8")
        tmp.replace(f)
        print(f"  {name:<28} P(target) {s['p_target']:.3f}  mass {s['mass_mean']:.3f}",
              flush=True)
        return rows
