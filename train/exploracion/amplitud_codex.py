"""Fit V30 anomaly corrections on prior blocks and score every third UTC hour."""

import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter


ROOT = Path(__file__).resolve().parent
CHANNELS = ("RH", "T", "U", "V")
DEN = np.array([25.360, 2.0652, 2.6776, 2.0876])
GRID = (70, 35)
ANGLE_LIMIT = np.deg2rad(10)


def load_block(data, block):
    pred, y, clima = (
        data[f"{block}_{key}"].astype(np.float64) for key in ("pred", "y", "clima")
    )
    hours = data[f"{block}_horas"]
    expected = (len(hours), GRID[0] * GRID[1], len(CHANNELS))
    if any(a.shape != expected or not np.isfinite(a).all() for a in (pred, y, clima)):
        raise ValueError(f"{block}: invalid maps for shape {expected}")
    if hours.ndim != 1 or not np.issubdtype(hours.dtype, np.integer):
        raise ValueError(f"{block}: expected integer UTC hour vector")
    if np.any((hours < 0) | (hours > 23)) or not np.any(hours % 3 == 0):
        raise ValueError(f"{block}: invalid UTC hours")
    return pred, y, clima, hours


def statistics(anomaly, target, hours):
    stats = []
    for group in range(8):
        a = anomaly[hours // 3 == group]
        b = target[hours // 3 == group]
        cross = (a[..., 2] * b[..., 3] - a[..., 3] * b[..., 2]).sum(axis=0)
        stats.append(np.column_stack(((a * a).sum(axis=0), (a * b).sum(axis=0), cross)))
    return np.stack(stats)


def slope(numerator, power):
    return np.divide(numerator, power, out=np.ones_like(numerator), where=power > 0)


def fitted_variants(stats):
    power, dot = stats[..., :4], stats[..., 4:8]
    spatial = slope(dot.sum(axis=0), power.sum(axis=0)).reshape(*GRID, 4)
    slopes = {
        "global": slope(dot.sum(axis=(0, 1)), power.sum(axis=(0, 1))),
        "utc3": slope(dot.sum(axis=1), power.sum(axis=1)),
        **{
            f"cell_sigma{sigma}": gaussian_filter(
                spatial, sigma=(sigma, sigma, 0), mode="reflect"
            ).reshape(-1, 4)
            for sigma in (2, 4)
        },
    }
    for name, k in slopes.items():
        for shrink in (0.5, 1.0):
            yield f"{name}_s{shrink:g}", {"type": name, "k": 1 + shrink * (k - 1)}

    for scope, totals in (("global", stats.sum(axis=(0, 1))), ("utc3", stats.sum(axis=1))):
        wind_power = totals[..., 2:4].sum(axis=-1)
        real = slope(totals[..., 6:8].sum(axis=-1), wind_power)
        imag = np.divide(
            totals[..., 8], wind_power, out=np.zeros_like(wind_power), where=wind_power > 0
        )
        angle = np.clip(np.arctan2(imag, real), -ANGLE_LIMIT, ANGLE_LIMIT)
        gain = np.maximum(0, real * np.cos(angle) + imag * np.sin(angle))
        for kind, p, q in (
            ("scale", real, np.zeros_like(real)),
            ("rotate", gain * np.cos(angle), gain * np.sin(angle)),
        ):
            for shrink in (0.5, 1.0):
                yield f"wind_{scope}_{kind}_s{shrink:g}", {
                    "type": f"wind_{scope}", "real": 1 + shrink * (p - 1), "imag": shrink * q
                }


def correct(pred, anomaly, hours, params):
    kind = params["type"]
    group = hours // 3
    if kind.startswith("wind"):
        real, imag = params["real"], params["imag"]
        if kind == "wind_utc3":
            real, imag = real[group, None], imag[group, None]
        u, v = anomaly[..., 2], anomaly[..., 3]
        corrected = pred.copy()
        corrected[..., 2] += (real - 1) * u - imag * v
        corrected[..., 3] += imag * u + (real - 1) * v
    else:
        k = params["k"]
        if kind == "utc3":
            k = k[group, None, :]
        corrected = pred + (k - 1) * anomaly
    corrected[..., 0] = np.clip(corrected[..., 0], 0, 100)
    return corrected


def error_metrics(pred, y, official, regimes):
    residual = pred - y
    squared = residual**2
    subsets = {"official": (residual[official], squared[official]), "all": (residual, squared)}
    metrics = {
        name: {
            "rmse": np.sqrt(errors.mean(axis=(0, 1))),
            "bias": differences.mean(axis=(0, 1)),
        }
        for name, (differences, errors) in subsets.items()
    }
    metrics["regimes"] = {
        name: {
            subset: {
                "rmse": np.sqrt(squared[mask][..., channels].mean(axis=0)),
                "bias": residual[mask][..., channels].mean(axis=0),
            } if mask.any() else None
            for subset, mask in (
                ("all", regime), ("official", regime & official[:, None])
            )
        }
        for name, (regime, channels) in regimes.items()
    }
    return metrics


def summary(records):
    deltas = np.stack([record["delta"] for record in records.values()])
    return {
        channel: {
            "mean_delta": float(deltas[:, i].mean()),
            "wins": int((deltas[:, i] > 0).sum()),
            "blocks": len(deltas),
            "min_delta": float(deltas[:, i].min()),
        }
        for i, channel in enumerate(CHANNELS)
    }


def channel_params(params, index):
    if params["type"].startswith("wind"):
        return {**params, "output_channel": CHANNELS[index]}
    return {"type": params["type"], "k": params["k"][..., index]}


def main():
    started = perf_counter()
    source = ROOT / "v30_bloques.npz"
    with source.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    with np.load(source, allow_pickle=False) as data:
        order = data["orden"].tolist()
        if len(set(order)) != 7 or order != sorted(order):
            raise ValueError("expected seven unique blocks in chronological order")
        indices = {b: data[f"{b}_idx"] for b in order}
        stats, baseline, results, folds = {}, {}, {}, {}
        for i, block in enumerate(order):
            pred, y, clima, hours = load_block(data, block)
            idx = indices[block]
            allowed = data[f"{block}_previos"].tolist()
            if idx.shape != hours.shape or np.any(np.diff(idx) <= 0):
                raise ValueError(f"{block}: invalid ordered row indices")
            if (bool(allowed) != bool(i) or len(set(allowed)) != len(allowed)
                    or any(b not in stats or indices[b][-1] >= idx[0] for b in allowed)):
                raise ValueError(f"{block}: invalid causal fitting blocks {allowed}")
            if np.any((pred[..., 0] < 0) | (pred[..., 0] > 100)):
                raise ValueError(f"{block}: V30 baseline RH outside [0, 100]")
            folds[block] = {
                "fit_blocks": allowed, "rows": len(idx), "official_rows": int((hours % 3 == 0).sum()),
                "idx_range": [int(idx[0]), int(idx[-1])],
            }
            anomaly = pred - clima
            if allowed:
                official = hours % 3 == 0
                regimes = {
                    "dry_RH": (y[..., 0] < 30, [0]),
                    "saturated_RH": (y[..., 0] >= 90, [0]),
                    "strong_wind_UV": (np.hypot(y[..., 2], y[..., 3]) >= 8, [2, 3]),
                }
                reference = error_metrics(pred, y, official, regimes)
                baseline[block] = reference
                fit = np.sum([stats[b] for b in allowed], axis=0)
                for variant, params in fitted_variants(fit):
                    updated = correct(pred, anomaly, hours, params)
                    metrics = error_metrics(updated, y, official, regimes)
                    delta = (reference["official"]["rmse"] - metrics["official"]["rmse"]) / (4 * DEN)
                    results.setdefault(variant, {})[block] = {"delta": delta, **metrics}
            stats[block] = statistics(anomaly, y - clima, hours)

    variants = {
        name: {"channels": summary(records), "by_block": records}
        for name, records in results.items()
    }
    all_fit = dict(fitted_variants(np.sum(list(stats.values()), axis=0)))
    best = {}
    for i, channel in enumerate(CHANNELS):
        eligible = [
            (variant["channels"][channel]["mean_delta"], name)
            for name, variant in variants.items() if variant["channels"][channel]["wins"] >= 4
        ]
        mean, name = max(eligible, default=(0, None))
        best[channel] = {
            "variant": name, **variants[name]["channels"][channel],
            "fit_all_7": channel_params(all_fit[name], i),
        } if mean > 0 else None

    duplicated_rows = sum(map(len, indices.values())) - len(np.unique(np.concatenate(list(indices.values()))))
    report = {
        "baseline": "V30", "input_sha256": sha256, "device": "CPU",
        "process_nice": os.getpriority(os.PRIO_PROCESS, 0),
        "channels": CHANNELS, "den": DEN, "order": order, "folds": folds,
        "fit": {
            "hours": "all UTC hours; groups floor(hour/3), ordered 00–02 through 21–23",
            "cell_map": "row-major south-first; smooth per-cell slope with reflect boundaries",
            "wind": "U+iV multiplied by real+i*imag; rotation capped at 10 degrees before shrink",
            "all_7_repeated_rows": duplicated_rows,
        },
        "score": "UTC hour % 3 == 0; (RMSE_base - RMSE_new) / (4 * den)",
        "baseline_by_block": baseline, "variants": variants, "best": best,
        "elapsed_seconds": perf_counter() - started,
    }
    output = ROOT / "amplitud_res.json"
    output.write_text(
        json.dumps(report, default=lambda array: array.tolist(), allow_nan=False, indent=2) + "\n"
    )
    for channel, winner in best.items():
        print(channel, {k: v for k, v in winner.items() if k != "fit_all_7"} if winner else None)


if __name__ == "__main__":
    main()
