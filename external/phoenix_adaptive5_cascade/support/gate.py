"""Compare completed successive Phoenix masks and retain the last accepted result."""
import json

import numpy as np
from pycocotools import mask as rle

MAX_ROUNDS = 5
THRESHOLD = 0.0


def encode_mask(mask):
    return rle.encode(np.asfortranarray(mask, dtype=np.uint8))


def pair_features(score, previous, candidate):
    old_area, new_area = map(float, (rle.area(previous), rle.area(candidate)))
    overlap = float(rle.area(rle.merge([previous, candidate], intersect=True)))
    _, _, width, height = rle.toBbox(candidate)
    return [score, np.log1p(old_area), (old_area-overlap)/max(old_area, 1),
            (new_area-overlap)/max(old_area, 1), new_area/max(width*height, 1),
            width/max(height, 1)]


class Gate:
    def __init__(self, path):
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.metadata = payload["metadata"]
        self.forests = payload["forests"]
        self.max_rounds = self.metadata["max_rounds"]
        if self.max_rounds not in (4, MAX_ROUNDS) or self.metadata["threshold"] != THRESHOLD:
            raise ValueError("Unexpected frozen stopping rule")
        if self.metadata["feature_version"] != 2 or set(self.forests) != {str(k) for k in range(2, self.max_rounds+1)}:
            raise ValueError("Expected one completed-mask comparison model per candidate round")

    def predict(self, round_number, features):
        values = np.asarray(features, dtype=np.float32).astype(float)
        forest = self.forests[str(round_number)]
        total = 0.
        for tree in forest:
            node = 0
            while tree[node][0] >= 0:
                feature, threshold, left, right = tree[node]
                node = left if values[feature] <= threshold else right
            total += tree[node][1]
        return total / len(forest)


def adaptive_refine(refiner, coarse, score, gate, verify_native=False):
    import torch
    from phoenix.utils.samrefiner import sam_input_prepare

    gains = []
    with torch.no_grad():
        binary = torch.as_tensor(coarse, dtype=torch.uint8, device=refiner.device)[None]
        dense = binary.float()
        for attempted in range(1, gate.max_rounds+1):
            prompts = sam_input_prepare(binary, refiner.predictor.features, refiner.predictor.transform)
            output = refiner.predictor.predict_torch(
                point_coords=prompts.get("point_coords"), point_labels=prompts.get("point_labels"),
                boxes=prompts.get("boxes"), input_masks=dense, multimask_output=True, smooth_kernel=1,
            )
            best = int(output["iou_predictions"][0].argmax())
            refined = output["masks"][0, best:best+1]
            candidate = refined[0].detach().cpu().numpy().astype(bool)
            if verify_native:
                expected = refiner.refine_current(coarse.astype(np.float32), refine_iters=attempted)
                if not np.array_equal(candidate, expected):
                    raise RuntimeError(f"Candidate at round {attempted} differs from native Phoenix")
            encoded = encode_mask(candidate)
            if attempted > 1:
                gain = (0.0 if encoded == previous_rle else
                        gate.predict(attempted, pair_features(score, previous_rle, encoded)))
                gains.append(gain)
                if gain <= THRESHOLD:
                    return previous, attempted-1, attempted, gains
            previous, previous_rle = candidate, encoded
            binary = refined.byte()
            dense = output["low_res_masks"][0, best:best+1]
        return previous, attempted, attempted, gains
