"""Score a folder of generated audio with the mirror test. Runs anywhere (no GPU).

    python -m mirror.analyze outputs/pilot --labels clips/labels.csv

Expects <out>/<clip>/<cond>/{orig,flip}_s<seed>.flac, the layout written by
mirror.guidance.run_grid. Any model's outputs can be scored if arranged this way.

Per clip and condition: pair orig/flip by seed, compute video effect and side
bias, average over seeds. The summary bootstraps over clips, not seeds.
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from mirror.metrics import bootstrap_ci, directed, lr_db, mirror_scores

FILE = re.compile(r"(orig|flip)_s(\d+)\.(flac|wav)$")


def read_labels(path) -> dict[str, float]:
    rows = (line for line in open(path) if line.strip() and not line.startswith("#"))
    return {r["clip"]: float(r["position"]) for r in csv.DictReader(rows)}


def score_folder(out_dir) -> list[dict]:
    """One row per (clip, condition), averaged over seeds that have both versions."""
    import soundfile as sf

    pairs = defaultdict(dict)  # (clip, cond) -> seed -> {orig: D, flip: D}
    for f in sorted(Path(out_dir).glob("*/*/*")):
        m = FILE.match(f.name)
        if not m:
            continue
        audio, _ = sf.read(f, always_2d=True)
        clip, cond = f.parent.parent.name, f.parent.name
        pairs[(clip, cond)].setdefault(int(m[2]), {})[m[1]] = lr_db(audio.T)

    rows = []
    for (clip, cond), seeds in sorted(pairs.items()):
        scores = [mirror_scores(s["orig"], s["flip"]) for s in seeds.values() if len(s) == 2]
        if not scores:
            continue
        effects = [s["video_effect"] for s in scores]
        rows.append({
            "clip": clip, "cond": cond, "n_seeds": len(scores),
            "video_effect": float(np.mean(effects)),
            "video_effect_seed_sd": float(np.std(effects)),
            "side_bias": float(np.mean([s["side_bias"] for s in scores])),
        })
    return rows


def summarize(rows: list[dict], labels: dict[str, float]) -> list[dict]:
    """Per condition: share moving the right way, slope against position, CIs over clips."""
    by_cond = defaultdict(list)
    for r in rows:
        if r["clip"] in labels:
            by_cond[r["cond"]].append(r)
    out = []
    for cond, rs in sorted(by_cond.items()):
        off = [r for r in rs if abs(labels[r["clip"]]) >= 0.2]
        ctrl = [r for r in rs if abs(labels[r["clip"]]) < 0.2]
        d = np.array([directed(r["video_effect"], labels[r["clip"]]) for r in off])
        pos = np.array([labels[r["clip"]] for r in rs])
        eff = np.array([r["video_effect"] for r in rs])
        slope = float(np.polyfit(pos, eff, 1)[0]) if len(rs) >= 2 and np.ptp(pos) > 0 else float("nan")
        out.append({
            "cond": cond, "n_clips": len(off), "n_controls": len(ctrl),
            "share_correct": float(np.mean(d > 0)) if len(d) else float("nan"),
            "share_correct_ci": bootstrap_ci((d > 0).astype(float)),
            "mean_directed_effect_db": float(np.mean(d)) if len(d) else float("nan"),
            "mean_directed_effect_ci": bootstrap_ci(d),
            "slope_db_per_unit": slope,  # should be negative: left sources -> positive D
            "control_abs_effect_db": float(np.mean([abs(r["video_effect"]) for r in ctrl])) if ctrl else float("nan"),
            "mean_abs_side_bias_db": float(np.mean([abs(r["side_bias"]) for r in rs])),
        })
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_dir")
    p.add_argument("--labels", default="clips/labels.csv")
    p.add_argument("--csv", help="also write per-clip rows here")
    a = p.parse_args(argv)

    rows = score_folder(a.out_dir)
    labels = read_labels(a.labels) if Path(a.labels).exists() else {}
    print(f"{'clip':20s} {'cond':16s} {'pos':>5s} {'seeds':>5s} {'effect dB':>10s} {'±sd':>6s} {'bias dB':>8s}")
    for r in rows:
        pos = labels.get(r["clip"])
        print(f"{r['clip']:20s} {r['cond']:16s} {pos if pos is not None else float('nan'):+5.2f} "
              f"{r['n_seeds']:5d} {r['video_effect']:+10.2f} {r['video_effect_seed_sd']:6.2f} "
              f"{r['side_bias']:+8.2f}")
    missing = sorted({r["clip"] for r in rows} - labels.keys())
    if missing:
        print(f"\nNo position label for: {', '.join(missing)} (add them to {a.labels})")
    for s in summarize(rows, labels):
        lo, hi = s["mean_directed_effect_ci"]
        clo, chi = s["share_correct_ci"]
        print(f"\n== {s['cond']}  ({s['n_clips']} off-centre clips, {s['n_controls']} controls)\n"
              f"  moved the correct way:  {s['share_correct']:.0%}  [95% CI {clo:.0%}-{chi:.0%}]\n"
              f"  mean directed effect:   {s['mean_directed_effect_db']:+.2f} dB  [{lo:+.2f}, {hi:+.2f}]\n"
              f"  slope vs position:      {s['slope_db_per_unit']:+.2f} dB per unit (want < 0)\n"
              f"  controls |effect|:      {s['control_abs_effect_db']:.2f} dB (want ~0)\n"
              f"  mean |side bias|:       {s['mean_abs_side_bias_db']:.2f} dB")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) + ["position"])
            w.writeheader()
            for r in rows:
                w.writerow({**r, "position": labels.get(r["clip"], "")})


if __name__ == "__main__":
    main()
