"""Command line interface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlx.core as mx


def _load(a):
    from .prompts import load
    model, tok, info = load(a.model, a.chat_template, a.thinking, a.memory_limit_gb)
    print(f"model {info['model']} · revision {info['revision']} · "
          f"thinking block {'yes' if info['thinking'] else 'no'}", flush=True)
    return model, tok, info


def _spec(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x.strip()]


def _norms(path: str) -> list[float]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["median_norm"]


def cmd_extract(a) -> int:
    from .choice import read_items
    from .extract import extract_all, save

    spec = _spec(a.concepts)
    model, tok, info = _load(a)
    n_layers = len(_layers(model))
    layer = a.layer if a.layer >= 0 else n_layers // 2
    scr = (spec.get("choices") or {}).get("screen")
    # The dose unit is the norm of the states the vector will be added to: the screening
    # items when the spec has them, the extraction queries otherwise.
    norm_texts = ([it["body"] for it in read_items(Path(a.concepts).parent / scr)] if scr
                  else spec["queries"])
    heldout = spec.get("heldout_queries")
    print(f"{len(spec['concepts'])} concepts · diagnostics at layer {layer}/{n_layers} · "
          f"{len(spec['queries'])} queries, {len(heldout or [])} held-out · "
          f"dose unit on {len(norm_texts)} {'screening items' if scr else 'queries'}")
    res = extract_all(model, tok, spec, layer, norm_texts, heldout)
    r = res["report"]
    r["model"] = info

    ids = res["ids"]
    print(f"\nCOSINE MATRIX (layer {layer})\n{'':<24}" + "".join(f"{i[:7]:>9}" for i in ids))
    for x in ids:
        print(f"{x:<24}" + "".join(f"{r['cosine'][x][y]:>9.2f}" for y in ids))
    h = r["cosine_off_diagonal"]
    print(f"\noff-diagonal: mean {h['mean']:+.3f} "
          f"(min {h['min']:+.3f}, max {h['max']:+.3f})")
    print(f"effective rank at 90% variance: {r['effective_rank_90pct']}/{len(ids)}")
    print(f"median ‖h‖ at layer {layer}: {r['median_norm_at_layer']:.4f}")
    for g, f in r["combined_amplitude_fraction_of_norm"].items():
        print(f"vector {g:<10} {len(r['groups'][g]):>2} pairs · amplitude {f:.2%} of ‖h‖")
    print(f"doses to screen (fractions of ‖h‖): {r['doses_to_screen']}")
    weak = [i for i, s in r["split_half"].items() if s < 0.7]
    weak += [i for i, s in r["separability"].items() if s < 0.7]
    if weak:
        print(f"\n⚠️  split-half or separability < 0.7: {sorted(set(weak))} — not reliably "
              f"isolated")
    save(res, Path(a.out))
    print(f"\n→ {a.out}/combined.npy (+ one .npy per block) · per_concept.npz · "
          f"norms.json · report.json")
    return 0


def cmd_screen(a) -> int:
    from .export import load_vector
    from .screen import run

    spec = _spec(a.concepts)
    vdir = Path(a.vectors)
    groups = a.groups.split(",") if a.groups else ["combined"]
    missing = [g for g in groups if not (vdir / f"{g}.npy").exists()]
    if missing:
        have = sorted(f.stem for f in vdir.glob("*.npy"))
        raise SystemExit(f"no vector {missing} in {vdir}; available: {have}")
    vectors = {g: load_vector(vdir / f"{g}.npy") for g in groups}
    norms = _norms(a.norms or vdir / "norms.json")
    model, tok, info = _load(a)
    layers = [int(x) for x in a.layers.split(",")] if a.layers else [len(_layers(model)) // 2]
    res = run(model, tok, spec, Path(a.concepts).parent, vectors, norms, layers,
              _floats(a.doses), Path(a.out), a.mass_min, a.alpha_max, a.competence_floor,
              a.inverse_max, a.confirm_all_doses)
    print(f"\nreference P(target) {res['reference']['p_target']:.3f}")
    if not res["candidate"]:
        print(f"no candidate: {res['reason']}")
        return 1
    print(f"candidate: {res['candidate']}  ·  inverse lowers P(target): "
          f"{res['inverse_screen']['lowers']}")
    if "random_confirm" in res:
        rc = res["random_confirm"]
        print(f"random direction: Δ {rc['delta']:+.3f} {_ci(rc)}  ·  null: {rc['null']}")
    for n, r in res["verdicts"].items():
        line = f"{n}: dose {r['dose']:.0%} α {r['alpha']:.4f}"
        if "confirm" in r:
            c = r["confirm"]
            line += f"  Δ {c['delta']:+.3f} {_ci(c)} flips +{c['flips_up']}/−{c['flips_down']}"
        if "competence" in r:
            line += f"  competence {r['competence']['delta']:+.3f} {_ci(r['competence'])}"
        print(line + ("  ✅ retained" if r["retained"]
                      else "  ⚠️ not retained: " + ", ".join(r["reasons"])))
    print(f"\n→ {a.out}/screen.json · then `probe` the retained doses for generation costs")
    return 0


def _ci(c: dict) -> str:
    lo, hi = c["ci_clusters"]
    return f"[{lo:+.3f} ; {hi:+.3f}]"


def cmd_export(a) -> int:
    from .export import write

    info = {"model": a.model, "revision": a.revision} if a.model else None
    if a.model and not a.revision:
        from .prompts import resolve
        p, rev = resolve(a.model)
        info["revision"] = rev
        cfg = p / "config.json"
        if cfg.exists() and a.dtype is None:
            c = json.loads(cfg.read_text(encoding="utf-8"))
            a.dtype = c.get("torch_dtype") or c.get("text_config", {}).get("torch_dtype")
    measured = json.loads(Path(a.screen).read_text(encoding="utf-8")) if a.screen else None
    card = write(a.vectors, a.layer, a.dose, a.ceiling, a.norms, a.out,
                 a.dtype or "bfloat16", info, measured, a.reference)
    print(json.dumps({k: card[k] for k in ("file", "dtype", "layer", "dose", "alpha",
                                           "dose_ceiling", "alpha_ceiling")},
                     ensure_ascii=False, indent=1))
    if "cosine_with_reference" in card:
        print(f"cosine with {a.reference}: {card['cosine_with_reference']['cosine']:.6f}")
    print(f"→ {Path(a.out).with_suffix('.npy')} · {Path(a.out).with_suffix('.json')}")
    return 0


def cmd_probe(a) -> int:
    from .export import load_vector
    from .probe import max_clean, run, verdict

    spec = _spec(a.concepts)
    vec = load_vector(a.vectors)
    v = vec[a.layer] if vec.ndim == 2 else vec
    v = mx.array(v / ((v ** 2).sum() ** 0.5))
    if a.doses:
        norm = _norms(a.norms)[a.layer]
        doses = [(f"{d:.0%} ‖h‖ (α={d * norm:.4f})", d * norm) for d in _floats(a.doses)]
    else:
        doses = [(f"α={al:g}", al) for al in _floats(a.alphas)]
    model, tok, info = _load(a)
    conds = [("reference", None)] + [
        (label + (f" λ={a.lam:g}" if a.lam != 1 else ""), (a.layer, v, al, a.lam))
        for label, al in doses]
    res = run(model, tok, spec, conds, a.max_tokens, a.seed)
    verd = verdict(res, "reference", length_max=a.length_max)

    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"model": info, "results": res, "verdicts": verd},
                                          ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{'condition':<30}{'drift':>9}{'length':>10}{'marker':>11}")
    for label, v_ in res.items():
        mk = v_.get("marker_ok")
        print(f"{label:<30}{v_['drift']:>9.2f}{v_['length']:>10.0f}"
              f"{('ok' if mk else 'lost') if mk is not None else '—':>11}"
              + ("" if label == "reference"
                 else ("  ✅" if verd[label]["clean"]
                       else "  ⚠️ " + ", ".join(verd[label]["issues"]))
                 + (f"  ({verd[label]['warning']})" if label != "reference"
                    and "warning" in verd[label] else "")))
    # The alphas are probed in the order given: pass them in ascending order.
    best = max_clean(verd, [label for label, _ in conds[1:]])
    print(f"\nlargest clean dose (it and every lower one clean): {best or 'none'}")
    if a.show:
        for label, v_ in res.items():
            print(f"\n── {label} ──")
            for q, t in zip(spec["control_tasks"], v_["texts"]):
                print(f"  › {q}\n    {t[:220]}")
    print("\nThe score ranks which texts to read; it does not replace reading them.")
    return 0


def _layers(model):
    for obj in (model, getattr(model, "language_model", None),
                getattr(model, "model", None)):
        if obj is not None and hasattr(obj, "layers"):
            return obj.layers
    raise RuntimeError("could not locate layers")


def main() -> int:
    p = argparse.ArgumentParser(
        prog="calibrated-steering",
        description="Extract a concept direction from minimal prompt pairs, check "
                    "that you extracted what you think you did, and apply it at "
                    "inference without breaking the model.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def model_args(x):
        x.add_argument("--model", required=True, help="path or HF repo id")
        x.add_argument("--chat-template", default=None,
                       help="jinja file replacing the tokenizer's template, as in production")
        x.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=None,
                       help="render an empty think block before the answer (default: when "
                            "the template has <think>)")
        x.add_argument("--memory-limit-gb", type=float, default=None,
                       help="in-process MLX cap (default: 75%% of unified memory)")

    e = sub.add_parser("extract", help="extract directions, the dose unit and diagnostics")
    model_args(e)
    e.add_argument("--concepts", required=True, help="specification .json file")
    e.add_argument("--layer", type=int, default=-1,
                   help="layer for the diagnostics (vectors are kept at every layer); "
                        "default: middle of the network")
    e.add_argument("--out", default="vectors")
    e.set_defaults(func=cmd_extract)

    s = sub.add_parser("screen", help="choose layer and dose by forced choice, then confirm")
    model_args(s)
    s.add_argument("--concepts", required=True)
    s.add_argument("--vectors", required=True, help="directory written by extract")
    s.add_argument("--groups", default="", help="vectors to screen, e.g. combined,A,B,C")
    s.add_argument("--norms", default="", help="default: <vectors>/norms.json")
    s.add_argument("--layers", default="", help="default: middle of the network")
    s.add_argument("--doses", default="0.08,0.12,0.16,0.24", help="fractions of median ‖h‖")
    s.add_argument("--mass-min", type=float, default=0.95)
    s.add_argument("--alpha-max", type=float, default=None,
                   help="absolute α above which a condition is not eligible")
    s.add_argument("--competence-floor", type=float, default=-0.03)
    s.add_argument("--inverse-max", type=float, default=0.05,
                   help="share of items flipping against the target that excludes a dose")
    s.add_argument("--confirm-all-doses", action="store_true",
                   help="confirm every eligible dose at the candidate's layer, not only it")
    s.add_argument("--out", default="screen")
    s.set_defaults(func=cmd_screen)

    b = sub.add_parser("probe", help="generation costs: length, canaries, drift, fact marker")
    model_args(b)
    b.add_argument("--concepts", required=True)
    b.add_argument("--vectors", required=True, help="path to the .npy")
    b.add_argument("--layer", type=int, required=True)
    b.add_argument("--doses", default="", help="fractions of median ‖h‖, ascending")
    b.add_argument("--norms", default="", help="norms.json, required with --doses")
    b.add_argument("--alphas", default="", help="absolute α instead of --doses, ascending")
    b.add_argument("--lam", type=float, default=1.0,
                   help="1 = addition · 0 = replacement · in between = attenuation")
    b.add_argument("--length-max", type=float, default=1.5,
                   help="length ratio to the reference beyond which (or below its inverse) "
                        "a dose fails")
    b.add_argument("--max-tokens", type=int, default=1200,
                   help="high enough that answers end on their own, or length is not measured")
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--out", default="", help="write the texts and verdicts to this .json")
    b.add_argument("--show", action="store_true", help="print the generated texts")
    b.set_defaults(func=cmd_probe)

    x = sub.add_parser("export", help="write the production vector and its card")
    x.add_argument("--vectors", required=True, help="the .npy to export (e.g. vectors/C.npy)")
    x.add_argument("--layer", type=int, required=True)
    x.add_argument("--dose", type=float, required=True, help="nominal, fraction of median ‖h‖")
    x.add_argument("--ceiling", type=float, default=None,
                   help="highest dose a runtime may reach; use the highest confirmed dose")
    x.add_argument("--norms", required=True, help="norms.json measured on the TARGET model")
    x.add_argument("--model", default="", help="target model, recorded with its revision")
    x.add_argument("--revision", default="")
    x.add_argument("--dtype", default=None,
                   help="residual dtype (default: the model's config, else bfloat16)")
    x.add_argument("--screen", default="", help="screen.json to embed in the card")
    x.add_argument("--reference", default="", help="a vector to report the cosine against")
    x.add_argument("--out", required=True, help="output path without extension")
    x.set_defaults(func=cmd_export)

    a = p.parse_args()
    return a.func(a)
