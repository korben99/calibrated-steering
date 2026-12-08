"""Choosing layer and dose by what the vector does to the decision, then confirming it.

Two disjoint item sets, so the choice is not confirmed on the data that made it:

  1. screen     every (vector, layer, dose) on the `screen` items. A condition is eligible
                when the two-letter mass stays ≥ mass_min (the model still answers the
                question) and α ≤ alpha_max when given. The eligible condition with the
                highest P(target) is the candidate.
  2. controls   the inverted vector at the candidate must lower P(target) on the screen
                items; a random direction at the same layer and α must have no effect on
                the confirm items (interval containing 0). Without both, a rise can be a
                generic perturbation rather than the concept.
  3. confirm    candidate against the unsteered reference on the `confirm` items, 95%
                interval over clusters. The effect is established when the lower bound > 0.
  4. competence candidate against the reference on two-option knowledge questions. The
                dose is excluded when the lower bound of the change < competence_floor.
                Choices flipping against the target beyond inverse_max (share of items)
                exclude it too: the mean can rise while the decision degrades.

Generation costs (length, canaries, drift) are measured afterwards by `probe` on the
retained doses: they need sampling and long outputs, and only make sense on candidates
that already move the decision.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .choice import Arms, contrast, read_items, summary
from .prompts import compose
from .tap import ResidualTap

MASS_MIN = 0.95
COMPETENCE_FLOOR = -0.03
INVERSE_MAX = 0.05


def _items(spec: dict, spec_dir: Path, key: str) -> list[dict] | None:
    p = (spec.get("choices") or {}).get(key)
    return read_items(spec_dir / p) if p else None


def _edit(v: np.ndarray, layer: int, alpha: float):
    import mlx.core as mx
    u = v[layer] / np.linalg.norm(v[layer])
    return (layer, mx.array(u.astype(np.float32)), float(alpha), 1.0)


def run(model, tok, spec: dict, spec_dir: Path, vectors: dict[str, np.ndarray],
        norms: list[float], layers: list[int], doses: list[float], out_dir: Path,
        mass_min: float = MASS_MIN, alpha_max: float | None = None,
        competence_floor: float = COMPETENCE_FLOOR, inverse_max: float = INVERSE_MAX,
        confirm_all_doses: bool = False) -> dict:
    sel = _items(spec, spec_dir, "screen")
    if not sel:
        raise SystemExit("the spec has no choices.screen items")
    conf, comp = _items(spec, spec_dir, "confirm"), _items(spec, spec_dir, "competence")
    system = spec.get("eval_system") or compose(spec["base_prompt"], None)
    out_dir = Path(out_dir)

    with ResidualTap(model) as tap:
        tap.selftest(model, tok)
        A = Arms(model, tok, tap, system, out_dir / "arms")
        ref = A.get("screen_ref", sel)
        if summary(ref)["mass_mean"] < mass_min:
            # The model does not answer the items as asked even without steering: P(target)
            # would then measure the format, not the choice. Lowering mass_min is a decision
            # about the instrument, to be made knowingly, not a default.
            result = {"reference": summary(ref), "candidate": None,
                      "reason": f"reference mass {summary(ref)['mass_mean']:.3f} < {mass_min}: "
                                "the items are not answered as asked on this model"}
            _write(out_dir, result)
            return result
        plan, crible = {}, {}
        for g, v in vectors.items():
            for layer in layers:
                for dose in doses:
                    name = f"screen_{g}_L{layer}_d{round(dose * 100)}"
                    plan[name] = (g, layer, dose, dose * norms[layer])
                    crible[name] = summary(A.get(name, sel, _edit(v, layer, dose * norms[layer])))
        eligible = {n: s for n, s in crible.items() if s["mass_mean"] >= mass_min
                    and (alpha_max is None or plan[n][3] <= alpha_max)}
        result = {"system_chars": len(system), "reference": summary(ref),
                  "screen": {n: {**s, "group": plan[n][0], "layer": plan[n][1],
                                 "dose": plan[n][2], "alpha": plan[n][3],
                                 "eligible": n in eligible} for n, s in crible.items()},
                  "rules": {"mass_min": mass_min, "alpha_max": alpha_max,
                            "competence_floor": competence_floor, "inverse_max": inverse_max}}
        if not eligible:
            result["candidate"] = None
            result["reason"] = "no condition keeps the two-letter mass (or α) within bounds"
            _write(out_dir, result)
            return result
        best = max(eligible, key=lambda n: eligible[n]["p_target"])
        g, layer, dose, alpha = plan[best]
        v = vectors[g]
        result["candidate"] = best
        inv = summary(A.get(f"{best}_inverse", sel, _edit(-v, layer, alpha)))
        result["inverse_screen"] = {**inv, "lowers": inv["p_target"] < result["reference"]["p_target"]}

        retained = [best]
        if confirm_all_doses:
            retained = sorted((n for n in eligible if plan[n][:2] == (g, layer)),
                              key=lambda n: plan[n][2])
        verdicts = {}
        if conf:
            ref_c = A.get("confirm_ref", conf)
            rnd = np.random.default_rng(1).standard_normal(v.shape).astype(np.float32)
            rc = contrast(A.get(f"confirm_random_L{layer}_d{round(dose * 100)}", conf,
                                _edit(rnd, layer, alpha)), ref_c)
            result["random_confirm"] = {**rc, "null": rc["ci_clusters"][0] <= 0 <= rc["ci_clusters"][1]}
        if comp:
            ref_k = A.get("competence_ref", comp)
        for n in retained:
            _, ln, dn, an = plan[n]
            e = _edit(v, ln, an)
            r = {"dose": dn, "alpha": an, "layer": ln, "group": g}
            if conf:
                c = contrast(A.get(n.replace("screen_", "confirm_", 1), conf, e), ref_c)
                r["confirm"] = c
                r["effect"] = c["ci_clusters"][0] > 0
                r["inverse_flips_excluded"] = c["flips_down"] > inverse_max * c["n"]
            if comp:
                k = contrast(A.get(n.replace("screen_", "competence_", 1), comp, e), ref_k)
                r["competence"] = k
                r["competence_excluded"] = k["ci_clusters"][0] < competence_floor
            reasons = [why for why, failed in (
                ("no confirmed effect", not r.get("effect", True)),
                ("choices flipped against the target", r.get("inverse_flips_excluded")),
                ("competence degraded", r.get("competence_excluded")),
                ("inverted vector does not lower P(target)", not result["inverse_screen"]["lowers"]),
                ("random direction has an effect", not result.get("random_confirm", {}).get("null", True)),
            ) if failed]
            r["reasons"] = reasons
            r["retained"] = not reasons
            verdicts[n] = r
        result["verdicts"] = verdicts
    _write(out_dir, result)
    return result


def _write(out_dir: Path, result: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "screen.json").write_text(json.dumps(result, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
