"""Fit stage-specific pair comparators and replay the sequential policy by held-out scene."""
import argparse
import contextlib
import io
import json
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from pycocotools import mask as rle
from sklearn.ensemble import RandomForestRegressor

from common import sha
from evaluate_iterations import EXPECTED, coco_score
from gate import MAX_ROUNDS, THRESHOLD, Gate, pair_features


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fit(roots, out):
    out.mkdir(parents=True, exist_ok=False)
    protocols = [read(d/"protocol.json") for d in roots]
    first = roots[0]
    for k, (d, spec) in enumerate(zip(roots, protocols), 1):
        if (spec["split"], spec["iterations"], spec["smoke"], spec["checkpoint_sha256"]) != ("val", k, False, EXPECTED):
            raise ValueError("Expected the full Phoenix A validation outputs in iteration order")
        for key in ("cache_frames_sha256", "boundary", "scenes"):
            if spec[key] != protocols[0][key]:
                raise ValueError(f"Iteration {k} differs on {key}")
        if spec["frontend"]["baseline_sha256"] != protocols[0]["frontend"]["baseline_sha256"]:
            raise ValueError("Frontend differs across validation runs")
        for name in ("coco_gt.json", "coco_before.json"):
            if sha(d/name) != sha(first/name):
                raise ValueError(f"Iteration {k} has different input: {name}")
    gt = read(first/"coco_gt.json")
    images = {im["id"]: PurePosixPath(im["file_name"].replace("\\", "/")) for im in gt["images"]}
    coarse = read(first/"coco_before.json")
    rounds = [read(d/"coco_after.json") for d in roots]
    tables = [pd.read_csv(d/"instance_metrics.csv").set_index("id", verify_integrity=True) for d in roots]
    counts = Counter()
    keys, scenes = [], []
    for original, *candidates in zip(coarse, *rounds, strict=True):
        image_id = original["image_id"]
        if any((row["image_id"], row["score"]) != (image_id, original["score"]) for row in candidates):
            raise ValueError("Prediction order differs across validation runs")
        path = images[image_id]
        scene = path.parents[1].name
        keys.append((f"{scene}_{path.stem}", counts[image_id]))
        scenes.append(scene)
        counts[image_id] += 1
    scenes = np.array(scenes)
    positions = {key: i for i, key in enumerate(keys)}
    columns = ["frame", "scene", "gt_index", "pred_index"]
    matched = tables[0].pred_index.notna()
    paired_positions = np.array([positions[row.frame, int(row.pred_index)] for row in tables[0][matched].itertuples()])
    for table, predictions in zip(tables, rounds):
        if not table[columns].equals(tables[0][columns]):
            raise ValueError("GT/prediction assignment differs across validation runs")
        if not np.array_equal([rle.area(predictions[i]["segmentation"]) for i in paired_positions],
                              (table.after_tp+table.after_fp)[matched]):
            raise ValueError("Mask order disagrees with paired records")

    valid = np.array([rle.area(p["segmentation"]) > 0 for p in coarse])
    training = valid[paired_positions]
    scores = np.zeros((len(keys), MAX_ROUNDS-1))
    payload = {"metadata": dict(
        feature_version=2, max_rounds=MAX_ROUNDS, threshold=THRESHOLD, training_split="val",
        fit_scenes=sorted({path.parents[1].name for path in images.values()}),
        fit_instances=int(training.sum()), checkpoint_sha256=EXPECTED,
        frontend_sha256=protocols[0]["frontend"]["baseline_sha256"],
        target="candidate minus previous Boundary IoU", boundary=protocols[0]["boundary"],
        source_sha256=[{name: sha(d/name) for name in ("protocol.json","instance_metrics.csv","coco_after.json")}
                       for d in roots],
    ), "forests": {}}
    full_fits = []
    for i in range(MAX_ROUNDS-1):
        previous, candidate = rounds[i:i+2]
        x = np.array([pair_features(p["score"], p["segmentation"], q["segmentation"])
                      for p,q in zip(previous,candidate)])
        y = (tables[i+1].after_boundary_iou - tables[i].after_boundary_iou)[matched].to_numpy()
        model = RandomForestRegressor(n_estimators=160, min_samples_leaf=16, random_state=17, n_jobs=1)
        for scene in np.unique(scenes):
            keep = training & (scenes[paired_positions] != scene)
            model.fit(x[paired_positions[keep]], y[keep])
            scores[scenes==scene,i] = model.predict(x[scenes==scene])
        identical = np.array([p["segmentation"] == q["segmentation"] for p,q in zip(previous,candidate)])
        scores[identical,i] = 0.0
        model.fit(x[paired_positions[training]], y[training])
        full_fits.append((x, model.predict(x)))
        trees = []
        for estimator in model.estimators_:
            tree = estimator.tree_
            trees.append([
                [int(f), float(t), int(l), int(r)] if l >= 0 else [-1, float(v[0,0])]
                for f,t,l,r,v in zip(tree.feature,tree.threshold,tree.children_left,tree.children_right,tree.value,strict=True)
            ])
        payload["forests"][str(i+2)] = trees
    model_path = out/"rollback_gate_val.json"
    model_path.write_text(json.dumps(payload,separators=(",",":")),encoding="utf-8")
    gate = Gate(model_path)
    for k, (x, expected) in enumerate(full_fits,2):
        assert np.allclose([gate.predict(k,row) for row in x],expected,rtol=0,atol=1e-12)

    accepted = np.where(valid, 1 + np.cumprod(scores>THRESHOLD, axis=1).sum(axis=1), 0)
    attempted = np.where(valid,np.minimum(accepted+1,MAX_ROUNDS),0)
    decisions = pd.DataFrame(keys,columns=["frame","pred_index"]).assign(selected=accepted,attempted=attempted)
    for k in range(2,MAX_ROUNDS+1):
        decisions[f"gain_round{k}"] = np.where(attempted>=k,scores[:,k-2],np.nan)
    decisions.to_csv(out/"replay_decisions.csv",index=False)
    picked = np.zeros(len(matched),dtype=int)
    picked[matched] = np.maximum(accepted[paired_positions]-1,0)
    summaries = []
    for k, table in enumerate(tables,1):
        summary = pd.read_csv(roots[k-1]/"paper_comparison.csv").set_index("stage").loc["after"]
        summaries.append(dict(method=f"fixed{k}", **{m: summary[m] for m in ("boundary_iou","iou","detail_proxy_recall","AP")},
                              mean_attempted_rounds=float(valid.mean()*k),mean_selected_rounds=float(valid.mean()*k)))
    result = dict(method="adaptive_rollback",mean_attempted_rounds=float(attempted.mean()),
                  mean_selected_rounds=float(accepted.mean()))
    for metric in ("boundary_iou","iou","detail_proxy_recall"):
        all_values = np.array([t["after_"+metric] for t in tables])
        result[metric] = float(np.nanmean(all_values[picked,np.arange(len(picked))]))
    predictions = [rounds[max(k-1,0)][i] for i,k in enumerate(accepted)]
    with contextlib.redirect_stdout(io.StringIO()):
        result["AP"] = coco_score(gt,predictions)["AP"]
    summaries.append(result)
    report = pd.DataFrame(summaries)
    report.to_csv(out/"replay_comparison.csv",index=False)
    print(report.to_string(index=False))
    print("Selected histogram",np.bincount(accepted,minlength=MAX_ROUNDS+1))
    print("Attempted histogram",np.bincount(attempted,minlength=MAX_ROUNDS+1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True, help="Folder containing A_iter1_val_v1 through A_iter4_val_v1")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    fit([args.root/f"A_iter{k}_val_v1" for k in range(1,MAX_ROUNDS+1)],args.out)
