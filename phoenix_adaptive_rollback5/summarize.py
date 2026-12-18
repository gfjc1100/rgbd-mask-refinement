"""Compare four- and five-round adaptive caps with the native fixed-round runs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from common import sha
from gate import MAX_ROUNDS, THRESHOLD
from validate_four import write_csv, write_json


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(out):
    fixed = tuple(f"fixed{k}" for k in range(1,MAX_ROUNDS+1))
    adaptive4, adaptive = "adaptive_rollback4", "adaptive_rollback5"
    methods = (*fixed, adaptive4, adaptive)
    specs = {name: read(out / name / "protocol.json") for name in methods}
    if any(specs[name]["strategy"] != name for name in fixed):
        raise ValueError("Run strategies are mislabeled")
    for name, cap in ((adaptive4, 4), (adaptive, MAX_ROUNDS)):
        if specs[name]["strategy"] != "adaptive_rollback" or specs[name]["gate"]["metadata"]["max_rounds"] != cap:
            raise ValueError(f"Invalid adaptive strategy or cap: {name}")
    if specs[adaptive]["gate"]["metadata"].get("parent_gate_sha256") != specs[adaptive4]["gate"]["sha256"]:
        raise ValueError("The two adaptive limits must share the original rounds 2–4 gate")
    if any(s["smoke"] for s in specs.values()):
        raise ValueError("Formal comparison requires all test frames")
    for key in ("split", "cache_frames_sha256", "checkpoint_sha256", "refiner_sha256", "frames", "boundary"):
        if any(s[key] != specs["fixed1"][key] for s in specs.values()):
            raise ValueError(f"Protocol mismatch: {key}")
    for file in ("coco_gt.json", "coco_before.json", "source_manifest.json"):
        if len({sha(out / name / file) for name in methods}) != 1:
            raise ValueError(f"Frozen inputs differ: {file}")
    routing = {name: read_csv(out / name / "routing.csv") for name in methods}
    keys = ("frame", "pred_index")
    identity = [tuple(row[k] for k in keys) for row in routing["fixed1"]]
    if any([tuple(row[k] for k in keys) for row in records] != identity for records in routing.values()):
        raise ValueError("Prediction identities differ across strategies")
    for short, extended in zip(routing[adaptive4], routing[adaptive], strict=True):
        early = tuple(f"gain_round{k}" for k in (2, 3, 4))
        for field in early:
            a, b = short[field], extended[field]
            if bool(a) != bool(b) or (a and not np.isclose(float(a), float(b), rtol=0, atol=1e-12)):
                raise ValueError(f"The two caps disagree before round 5: {short['frame']}")
        reached_five = int(short["selected"]) == 4
        if reached_five != (int(extended["attempted"]) == 5):
            raise ValueError("Round 5 must be attempted exactly when round 4 was accepted")
        if not reached_five and any(short[k] != extended[k] for k in ("selected", "attempted")):
            raise ValueError("An instance that stopped before round 5 changed its route")
    round_ids = [int(row["selected"]) for row in routing[adaptive]]
    for first, result in zip(routing["fixed1"],routing[adaptive],strict=True):
        attempted, selected = int(result["attempted"]), int(result["selected"])
        gains = [result[f"gain_round{k}"] for k in range(2,MAX_ROUNDS+1)]
        if not int(first["attempted"]):
            if attempted or selected or any(gains):
                raise ValueError("Empty prompts must have zero attempts")
            continue
        if not 2 <= attempted <= MAX_ROUNDS or any(gains[attempted-1:]):
            raise ValueError("Invalid attempted round log")
        evaluated = [float(value) for value in gains[:attempted-1]]
        if not np.isfinite(evaluated).all() or any(v<=THRESHOLD for v in evaluated[:-1]):
            raise ValueError("A rejected candidate must terminate the run")
        if selected != attempted-int(evaluated[-1]<=THRESHOLD):
            raise ValueError("Rollback must return the last accepted mask")
        if selected == attempted and attempted != MAX_ROUNDS:
            raise ValueError("Accepted candidate must trigger another attempt below the cap")
    predictions = [read(out / name / "coco_after.json") for name in methods]
    for selected, short, *masks in zip(round_ids, routing[adaptive4], *predictions, strict=True):
        if masks[-1] != masks[max(selected-1,0)]:
            raise ValueError("Adaptive mask differs from the corresponding native fixed round")
        if masks[-2] != masks[max(int(short['selected'])-1,0)]:
            raise ValueError("The four-round adaptive mask differs from its native fixed round")
    table, metrics = [], {}
    for name in methods:
        folder = out / name
        after = read(folder / "summary.json")["comparison"][1]
        attempted = [int(row["attempted"]) for row in routing[name]]
        selected = [int(row["selected"]) for row in routing[name]]
        times = [float(row["phoenix_ms"]) for row in read_csv(folder / "phoenix_timing.csv")]
        table.append(dict(method=name, **{k: after[k] for k in ("iou", "boundary_iou", "AP", "precision",
                                                                "completeness", "detail_proxy_recall")},
                          **{f"selected_round{k}":selected.count(k) for k in range(MAX_ROUNDS+1)},
                          **{f"attempted_round{k}":attempted.count(k) for k in range(MAX_ROUNDS+1)},
                          decoder_calls=sum(attempted), mean_attempted_rounds=float(np.mean(attempted)),
                          mean_selected_rounds=float(np.mean(selected)),
                          phoenix_mean_ms_after_10_frames=float(np.mean(times[10:])) if len(times)>10 else None))
        metrics[name] = read_csv(folder / "instance_metrics.csv")
    comparisons = {}
    rng = np.random.default_rng(17)
    for reference in (*fixed, adaptive4):
        deltas = {}
        scenes = [row["scene"] for row in metrics[reference]]
        _, group = np.unique(scenes, return_inverse=True)
        counts = np.bincount(group)
        draws = rng.integers(len(counts), size=(5000, len(counts)))
        for left, right in zip(metrics[reference], metrics[adaptive], strict=True):
            if any(left[k] != right[k] for k in ("id","frame","gt_index","pred_index","scene")):
                raise ValueError("Paired GT identities differ")
        for metric in ("iou", "boundary_iou", "detail_proxy_recall"):
            field = "after_" + metric
            eligible = np.array([bool(row[field]) for row in metrics[reference]])
            if not np.array_equal(eligible, [bool(row[field]) for row in metrics[adaptive]]):
                raise ValueError(f"Paired metric eligibility changed: {metric}")
            if not eligible.any():
                continue
            delta = np.array([float(row[field] or 0) for row in metrics[adaptive]])
            delta -= [float(row[field] or 0) for row in metrics[reference]]
            sums = np.bincount(group, weights=delta)
            denominator = np.bincount(group, weights=eligible)[draws].sum(axis=1)
            valid = denominator > 0
            samples = sums[draws[valid]].sum(axis=1) / denominator[valid]
            deltas[metric] = dict(delta_pp=100*float(delta[eligible].mean()),
                                  scene_ci95_pp=(100*np.quantile(samples,[.025,.975])).tolist())
        comparisons[f"{adaptive}_minus_{reference}"] = deltas
    write_csv(out / "comparison.csv", table)
    write_json(out / "paired_deltas.json", comparisons)
    lookup = dict(zip(identity, routing[adaptive], strict=True))
    review = []
    for k in range(2,MAX_ROUNDS+1):
        accepted, improved, deltas = [], [], []
        for old, new in zip(metrics[f"fixed{k-1}"],metrics[f"fixed{k}"],strict=True):
            if not old["pred_index"]:
                continue
            route = lookup[old["frame"],old["pred_index"]]
            if int(route["attempted"]) < k:
                continue
            delta = float(new["after_boundary_iou"])-float(old["after_boundary_iou"])
            accepted.append(float(route[f"gain_round{k}"])>THRESHOLD)
            improved.append(delta>0)
            deltas.append(delta)
        go, better, delta = [np.array(v,dtype=t) for v,t in ((accepted,bool),(improved,bool),(deltas,float))]
        review.append(dict(candidate_round=k,matched_attempted=len(go),accepted=int(go.sum()),
                           accepted_improved=int((go&better).sum()), rejected_improved=int((~go&better).sum()),
                           accepted_gain_pp=100*float(delta[go].mean()) if go.any() else None,
                           rejected_gain_pp=100*float(delta[~go].mean()) if (~go).any() else None))
    write_csv(out/"gate_screening.csv",review)
    print(json.dumps(table, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    summarize(parser.parse_args().out)
