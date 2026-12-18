import argparse
import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace


def check(runner, root, out, torch):
    import numpy as np
    import yaml
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_yolo_dataset
    from ultralytics.utils.loss import v8SegmentationLoss
    from rgbd_early_common import DEPTH_DEFAULTS, pack_input
    from neighbor_backend import NeighborLoss
    study = root / "run-modify/spatial_abcd_stage1_cloud_v2"
    data = {**DEPTH_DEFAULTS, **yaml.safe_load((study/"data.yaml").read_text()), "nc": 1,
            "_er_cache_dir": str(out/"cache")}
    cases = [("scene_0062", "0001"), ("scene_0000", "0001"), ("scene_0000", "0060")]
    files = [root/"datasets-new/train"/s/"rgb"/(f+".png") for s,f in cases]
    manifest = out/"samples.txt"
    manifest.write_text("\n".join(map(str,files))+"\n", encoding="utf-8")
    model, init = runner.build_model(root, data, "fixed", 0)
    model.args = get_cfg(overrides={"task":"segment","overlap_mask":True})
    model.yaml["neighbor_lambda"] = 0
    model.train()
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    results = {}
    for name, mosaic, mixup in (("three_cases",0.,0.),("mosaic",1.,0.),("mixup",1.,1.)):
        cfg = get_cfg(overrides=dict(task="segment", imgsz=640, batch=3, workers=0, mosaic=mosaic,
                                     mixup=mixup, scale=0. if name=="three_cases" else .5,
                                     translate=0. if name=="three_cases" else .1,
                                     fliplr=0. if name=="three_cases" else .5))
        dataset = build_yolo_dataset(cfg,str(manifest),3,data,mode="train",rect=False)
        samples = [dataset[i] for i in range(3)]
        batch = dataset.collate_fn(samples)
        batch["img"] = batch["img"].float()/255
        batch = pack_input(batch,data)
        preds = model(batch["img"])
        original = v8SegmentationLoss(model).loss(preds,batch)[0]
        loss = NeighborLoss(model)
        loss.inspect = True
        zero = loss.loss(preds,batch)[0]
        params = [p for p in model.parameters() if p.requires_grad]
        def gradients(value, tensors):
            return torch.autograd.grad(value.sum(),tensors,retain_graph=True,allow_unused=True)
        assert torch.equal(original,zero)
        g0 = gradients(original,params)
        gz = gradients(zero,params)
        assert all((x is None and y is None) or (x is not None and y is not None and torch.equal(x,y))
                   for x,y in zip(g0,gz))
        baseline = {i: gradients(zero,[logits])[0] for i,_,_,logits,_ in loss.records}
        loss.weight = 1
        one = loss.loss(preds,batch)[0]
        details = []
        for i, assigned, gt, logits, region in loss.records:
            gradient = gradients(one,[logits])[0]
            assert torch.equal(gradient, baseline[i]*(1+region))
            ids = batch["semantic_mask"][i]
            details.append(dict(file=Path(batch["im_file"][i]).as_posix(),anchors=len(assigned),
                                indices=assigned.unique().tolist(), eligible=loss.entries[len(details)],
                                weighted_anchor_pixels=int(region.sum()),tube_anchor_pixels=int((region & (ids==42)).sum())))
        assert all(g is None or torch.isfinite(g).all() for g in gradients(one,params))
        if name=="three_cases":
            by_file = {str(Path(d["file"])):d for d in details}
            assert by_file[str(files[0])]["tube_anchor_pixels"]>0
            assert by_file[str(files[1])]["eligible"]>0
            assert by_file[str(files[2])]["eligible"]==0
        if name=="mixup":
            assert all(batch["neighbor_mixup"]) and sum(loss.entries)==0 and torch.equal(zero,one)
        if name=="mosaic":
            assert sum(loss.entries)>0
        results[name]=dict(images=details,mixed=sum(batch["neighbor_mixup"]),lambda0_exact=True,
                           lambda1_gradient_verified=True,seg_loss=[float(v.detach()[1]) for v in (zero,one)])
    ref = runner.read(study/"runs/fixed_seed0/initialization.json")
    runner.write(out/"real_batch.json",dict(passed=True,initial_hash=init["initial_state_sha256"],
        reference_initial_hash=ref["initial_state_sha256"],runs=results))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["check","pair","smoke-pair"])
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--device",default="0")
    args=parser.parse_args()
    root,out=args.root.resolve(),args.out.resolve()
    sys.path.insert(0,str(root/"run-modify/spatial_abcd_stage1_code_v1/package/tools"))
    import train_scene104_spatial as runner
    original_backend=runner.backend
    def backend(root,out):
        torch=original_backend(root,out)
        import neighbor_backend
        neighbor_backend.install()
        return torch
    runner.backend=backend
    if args.action=="check":
        out.mkdir(parents=True,exist_ok=True)
        check(runner,root,out,backend(root,out))
        return
    config=SimpleNamespace(root=root,out=out,smoke=args.action=="smoke-pair",device=args.device,seed=0)
    sources=runner.source_paths
    here=Path(__file__).parent
    runner.source_paths=lambda root:{**sources(root),**{f:here/f for f in ("neighbor_backend.py","neighbor_trial.py")}}
    runner.VARIANTS=("neighbor0","neighbor1")
    if not out.exists():
        runner.prepare(config)
    torch=backend(root,out)
    checks=out/"checks"
    checks.mkdir(exist_ok=True)
    check(runner,root,checks,torch)
    real=runner.read(checks/"real_batch.json")
    if not config.smoke:
        assert real["initial_hash"]==real["reference_initial_hash"]
    runner.write(checks/"preflight.json",real)
    original_build=runner.build_model
    def build(root,data,variant,seed):
        model,report=original_build(root,data,"fixed",seed)
        assert report["initial_state_sha256"]==real["initial_hash"]
        model.yaml.update(neighbor_lambda=int(variant[-1]),neighbor_log=str(out/(variant+"_counts.jsonl")))
        report.update(neighbor_lambda=int(variant[-1]),mixup_neighbor_supervision=False)
        return model,report
    runner.build_model=build
    for variant in ("neighbor0","neighbor1"):
        config.variant=variant
        if not (out/"runs"/(variant+"_seed0")/"completed.json").exists():
            runner.train(config)


if __name__=="__main__":
    main()

