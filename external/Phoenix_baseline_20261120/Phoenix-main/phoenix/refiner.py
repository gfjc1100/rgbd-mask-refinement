# Copyright (c) 2026-present Naver Cloud Corp.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""High-level mask-refinement API.

``PhoenixRefiner`` turns the low-level :class:`~phoenix.predictor.Predictor`
into a one-call interface: given an image and a noisy mask it derives
point/box prompts from the noisy mask (following SAMRefiner's prompt sampling)
and runs the decoder for a few refinement iterations, feeding each prediction
back in as the dense mask prompt of the next step.
"""
import numpy as np
import torch

from .predictor import Predictor
from .utils.samrefiner import sam_input_prepare


class PhoenixRefiner:
    def __init__(self, model):
        """``model`` is a built Phoenix network (see :func:`phoenix.build.build_phoenix`)."""
        self.model = model
        self.predictor = Predictor(model)

    @property
    def device(self):
        return self.model.device

    def set_image(self, image: np.ndarray):
        """Cache the encoder embedding for ``image`` (HWC uint8 RGB)."""
        self.predictor.set_image(np.ascontiguousarray(image).astype(np.uint8))

    @torch.no_grad()
    def refine(
        self,
        image: np.ndarray,
        noisy_mask: np.ndarray,
        refine_iters: int = 5,
        smooth_kernel: int = 1,
        binarize_input: bool = True,
        multimask_output: bool = True,
    ) -> np.ndarray:
        """Refine ``noisy_mask`` for ``image``.

        Args:
            image: HxWx3 uint8 RGB image.
            noisy_mask: HxW mask, either binary or in [0, 1].
            refine_iters: number of refinement iterations (5 for instance/
                semantic masks, 1 for already fine-grained masks).
            smooth_kernel: optional average-pool smoothing of the logits.
            binarize_input: threshold the input mask at 0.5 before use (set
                False to keep soft coarse masks, as in the DIS setting).
            multimask_output: let the decoder emit candidate masks and keep the
                one with the highest predicted IoU.

        Returns:
            HxW boolean refined mask at the original image resolution.
        """
        self.set_image(image)
        return self.refine_current(
            noisy_mask, refine_iters=refine_iters, smooth_kernel=smooth_kernel,
            binarize_input=binarize_input, multimask_output=multimask_output,
        )

    @torch.no_grad()
    def refine_current(
        self,
        noisy_mask: np.ndarray,
        refine_iters: int = 5,
        smooth_kernel: int = 1,
        binarize_input: bool = True,
        multimask_output: bool = True,
        return_logits: bool = False,
    ):
        """Refine ``noisy_mask`` against the image already cached via ``set_image``.

        Useful when refining many masks for the same image (e.g. instance
        segmentation) so the encoder runs only once.

        Returns the boolean HxW mask, or ``(mask, prob)`` if ``return_logits``
        where ``prob`` is the selected mask's sigmoid probability map (used by
        semantic segmentation to resolve multi-class pixel conflicts).
        """
        device = self.device

        mask = torch.as_tensor(noisy_mask, dtype=torch.float, device=device)
        if mask.dim() == 2:
            mask = mask.unsqueeze(0)
        if binarize_input:
            mask = (mask > 0.5).float()

        mask_input = mask.clone()           # dense mask prompt (full res on iter 0)
        cur_bin = (mask > 0.5).byte()       # binary mask used to derive prompts
        refined = cur_bin

        for _ in range(max(1, refine_iters)):
            prompts = sam_input_prepare(cur_bin, self.predictor.features, self.predictor.transform)
            out = self.predictor.predict_torch(
                point_coords=prompts.get("point_coords"),
                point_labels=prompts.get("point_labels"),
                boxes=prompts.get("boxes"),
                input_masks=mask_input,
                multimask_output=multimask_output,
                smooth_kernel=smooth_kernel,
            )
            masks = out["masks"][0]
            feats = out["low_res_masks"][0]
            scores = out["iou_predictions"][0]
            best = int(scores.argmax())
            refined = masks[best:best + 1]      # keep the channel dim -> (1, H, W)
            mask_input = feats[best:best + 1]
            cur_bin = refined.byte()
            prob = out["logits"][0][best:best + 1]

        mask_np = refined[0].detach().cpu().numpy().astype(bool)
        if return_logits:
            return mask_np, prob[0].detach().cpu().numpy()
        return mask_np

    @torch.no_grad()
    def refine_batch(
        self,
        noisy_masks,
        refine_iters: int = 5,
        smooth_kernel: int = 1,
        binarize_input: bool = True,
        multimask_output: bool = True,
        return_logits: bool = False,
        max_batch: int = 32,
    ):
        """Refine many masks of the **same** image in one batched decoder pass.

        Masks of an image are independent given the shared image embedding, so
        they can be stacked along the batch dimension — the decoder runs once
        per refinement iteration for the whole group instead of once per mask.
        ``set_image`` must have been called first. ``max_batch`` caps the group
        size per decoder call to bound memory (images with many instances).

        Args:
            noisy_masks: a list of HxW masks (or an (M, H, W) array), all for
                the current image.
        Returns:
            list of M boolean HxW masks, or ``(masks, probs)`` if
            ``return_logits`` (probs = list of M HxW sigmoid maps).
        """
        device = self.device
        masks = [torch.as_tensor(m, dtype=torch.float, device=device) for m in noisy_masks]
        M = len(masks)
        out_masks = [None] * M
        out_probs = [None] * M

        for s in range(0, M, max_batch):
            chunk = list(range(s, min(M, s + max_batch)))
            batch = torch.stack([masks[i] for i in chunk], dim=0)   # [m, H, W]
            if binarize_input:
                batch = (batch > 0.5).float()
            mask_input = batch.clone()
            cur_bin = (batch > 0.5).byte()
            ar = torch.arange(len(chunk), device=device)

            refined = cur_bin
            prob = None
            for _ in range(max(1, refine_iters)):
                prompts = sam_input_prepare(cur_bin, self.predictor.features, self.predictor.transform)
                out = self.predictor.predict_torch(
                    point_coords=prompts.get("point_coords"),
                    point_labels=prompts.get("point_labels"),
                    boxes=prompts.get("boxes"),
                    input_masks=mask_input,
                    multimask_output=multimask_output,
                    smooth_kernel=smooth_kernel,
                )
                scores = out["iou_predictions"]      # [m, num_tokens]
                best = scores.argmax(dim=1)           # [m]
                refined = out["masks"][ar, best]      # [m, H, W]
                mask_input = out["low_res_masks"][ar, best]
                cur_bin = refined.byte()
                prob = out["logits"][ar, best]        # [m, H, W]

            for j, i in enumerate(chunk):
                out_masks[i] = refined[j].detach().cpu().numpy().astype(bool)
                if return_logits:
                    out_probs[i] = prob[j].detach().cpu().numpy()

        if return_logits:
            return out_masks, out_probs
        return out_masks
