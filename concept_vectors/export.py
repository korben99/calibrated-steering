"""Turning a measured vector into a production file, and the card that says what it is.

The production file is what a runtime loads and adds at one layer, `h ← h + α·v`:

  shape      (L, d), one unit row per layer, so a runtime that indexes the layer and one
             that does not normalise both get the vector that was measured.
  dtype      the model's residual dtype (bfloat16 for most MLX checkpoints). A runtime
             that adds the vector without casting it would otherwise promote every later
             layer to float32: an arithmetic that was never measured.
  α          absolute, = dose × median ‖h‖ at the layer. The nominal dose and a ceiling are
             both recorded, for a runtime that modulates α between the two.

The card records the model revision, the dose unit, the vector's provenance and what was
measured, so that a vector found on disk months later can be traced and re-checked.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path

import numpy as np

DTYPES = {"bfloat16", "float16", "float32"}


def load_vector(path: str | Path) -> np.ndarray:
    """A .npy as float32 numpy. numpy cannot read bfloat16, which MLX writes in the same
    container, so that case goes through MLX."""
    try:
        return np.load(path).astype(np.float32)
    except ValueError:
        import mlx.core as mx
        return np.array(mx.load(str(path)).astype(mx.float32))


def unit_rows(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 0, v / np.where(n > 0, n, 1), 0).astype(np.float32)


def write(vectors: str, layer: int, dose: float, ceiling: float | None, norms_file: str,
          out: str, dtype: str = "bfloat16", model_info: dict | None = None,
          measured: dict | None = None, reference: str | None = None) -> dict:
    """Write `<out>.npy` and `<out>.json`; re-read the file and check it before returning."""
    import mlx.core as mx

    if dtype not in DTYPES:
        raise SystemExit(f"dtype {dtype!r}: expected one of {sorted(DTYPES)}")
    src = load_vector(vectors)
    if src.ndim != 2 or not 0 <= layer < src.shape[0]:
        raise SystemExit(f"{vectors}: shape {src.shape}, layer {layer} out of range")
    nrm = json.loads(Path(norms_file).read_text(encoding="utf-8"))["median_norm"]
    if len(nrm) != src.shape[0]:
        raise SystemExit(f"{norms_file}: {len(nrm)} layers, vector has {src.shape[0]}")
    if ceiling is not None and ceiling < dose:
        raise SystemExit(f"ceiling {ceiling} below the nominal dose {dose}")

    rows = unit_rows(src)
    out_npy, out_json = Path(out).with_suffix(".npy"), Path(out).with_suffix(".json")
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    mx.save(str(out_npy), mx.array(rows).astype(getattr(mx, dtype)))

    back = mx.load(str(out_npy))
    got = np.array(back.astype(mx.float32))
    cos = float(got[layer] @ rows[layer] / np.linalg.norm(got[layer]))
    if str(back.dtype).split(".")[-1] != dtype or back.shape != tuple(rows.shape) or cos < 0.9999:
        raise SystemExit(f"re-read check failed: dtype {back.dtype}, shape {back.shape}, "
                         f"cos {cos:.6f}")

    alpha = dose * nrm[layer]
    card = {
        "file": out_npy.name,
        "sha256": hashlib.sha256(out_npy.read_bytes()).hexdigest(),
        "created": _dt.date.today().isoformat(),
        "layer": layer, "shape": list(rows.shape), "dtype": dtype,
        "rows": "unit vectors, one per layer; only `layer` is meant to be applied",
        "application": "h ← h + α·v at the output of decoder layer `layer`, every position",
        "dose": dose, "alpha": round(alpha, 4),
        "dose_ceiling": ceiling,
        "alpha_ceiling": round(ceiling * nrm[layer], 4) if ceiling is not None else None,
        "dose_unit": {"median_norm_at_layer": nrm[layer], "norms_file": str(norms_file)},
        "source": {"vectors": str(vectors), "re_read_cosine": round(cos, 6)},
        "model": model_info or {},
        "measured": measured or {},
    }
    if reference:
        r = load_vector(reference)
        rv = r[layer] if r.ndim == 2 else r
        card["cosine_with_reference"] = {"file": str(reference),
                                         "cosine": float(rv @ rows[layer] / np.linalg.norm(rv))}
    out_json.write_text(json.dumps(card, ensure_ascii=False, indent=1), encoding="utf-8")
    return card
