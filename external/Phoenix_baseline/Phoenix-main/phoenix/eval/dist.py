# Copyright (c) 2026-present Naver Cloud Corp.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Minimal torch.distributed helpers for multi-GPU evaluation.

Evaluation is embarrassingly parallel: each rank refines a disjoint shard of
the images and the per-rank results are merged on rank 0 for final scoring.
When run on a single process all helpers degrade to no-ops.
"""
import os
import torch
import torch.distributed as dist


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_dist() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_dist() else 1


def is_main() -> bool:
    return get_rank() == 0


def barrier() -> None:
    if is_dist():
        dist.barrier()


def setup() -> int:
    """Initialise the process group from torchrun env vars; returns local rank.

    Returns 0 (and does nothing) when not launched distributed.
    """
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size <= 1:
        return 0
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return local_rank


def cleanup() -> None:
    if is_dist():
        dist.destroy_process_group()


def gather_lists(local_list):
    """Gather a python list from every rank onto rank 0 (flattened).

    On non-main ranks (or single process) returns the local list unchanged on
    rank 0 and an empty list elsewhere.
    """
    if not is_dist():
        return list(local_list)
    world_size = get_world_size()
    gathered = [None] * world_size if is_main() else None
    dist.gather_object(local_list, gathered, dst=0)
    if not is_main():
        return []
    out = []
    for part in gathered:
        out.extend(part)
    return out


def all_reduce_sum(array):
    """In-place SUM all-reduce of a numpy array / scalar; returns a numpy array."""
    import numpy as np
    t = torch.as_tensor(np.asarray(array, dtype=np.float64)).cuda()
    if is_dist():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.cpu().numpy()
