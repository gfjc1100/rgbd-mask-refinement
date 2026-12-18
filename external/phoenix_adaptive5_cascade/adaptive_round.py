"""Read the accepted candidate and its ownership inputs from one Phoenix pass."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from gate import adaptive_refine


@dataclass
class Route:
    mask: np.ndarray
    selected: int
    attempted: int
    gains: list
    ownership_inputs: tuple | None = None


def ownership_inputs(refiner, coarse, saved):
    features, raw_candidates, quality = saved
    model, predictor = refiner.model, refiner.predictor
    best = int(quality[0, :model.num_mask_tokens].argmax())
    raw = raw_candidates[:, best:best + 1]
    original = model.postprocess_masks(raw, predictor.input_size, predictor.original_size)
    coarse_tensor = torch.as_tensor(coarse, device=raw.device, dtype=torch.float32)[None, None]
    prompt = predictor.transform.apply_mask_torch(coarse_tensor, predictor.input_mask_size)
    prompt = model.mask_preprocess(prompt, predictor.input_mask_size)
    if prompt.shape[-2:] != features.shape[-2:]:
        prompt = F.interpolate(prompt, features.shape[-2:], mode='nearest')
    inputs = torch.cat((features, ((raw - model.mask_threshold) / 8).clamp(-1, 1),
                        prompt), dim=1)
    return inputs, original - model.mask_threshold, coarse_tensor


@torch.no_grad()
def run_adaptive(refiner, coarse, score, gate, *, need_features=False, verify_native=False):
    if not coarse.any():
        return Route(coarse, 0, 0, [])
    completed = []

    def capture(_module, _inputs, output):
        # The predictor subsequently rewrites the output dictionary. Keep the raw tensors.
        completed.append((output['upscaled_embedding'], output['masks'][-1],
                          output['iou_predictions']))

    hook = refiner.model.decoder.register_forward_hook(capture) if need_features else None
    try:
        mask, selected, attempted, gains = adaptive_refine(refiner, coarse, score, gate)
    finally:
        if hook is not None:
            hook.remove()
    if not 1 <= selected <= attempted <= gate.max_rounds or len(gains) != attempted - 1:
        raise RuntimeError(f'Invalid rollback route: selected={selected}, attempted={attempted}')
    inputs = None
    if need_features:
        if len(completed) != attempted:
            raise RuntimeError(f'Expected {attempted} decoder calls, captured {len(completed)}')
        inputs = ownership_inputs(refiner, coarse, completed[selected - 1])
        if not np.array_equal((inputs[1][0, 0] > 0).cpu().numpy(), mask):
            raise RuntimeError('Ownership score and final mask disagree on their accepted round')
    if verify_native:
        native = refiner.refine_current(coarse.astype(np.float32), refine_iters=selected)
        if not np.array_equal(native, mask):
            raise RuntimeError(f'Adaptive mask differs from the native candidate at round {selected}')
    return Route(mask, selected, attempted, gains, inputs)
