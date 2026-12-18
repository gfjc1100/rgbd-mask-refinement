"""Independent RGB/depth backbones, with one-way P3/P4/P5 fusion.

The four-channel tensor is a transport container for the paired YOLO loader,
NOT a four-channel convolution: it is split before either backbone runs.
Spatial gate generation is a single-direction adaptation of CMX SpatialWeights,
not the full CMX module and not QSFNet ER.
"""
from copy import deepcopy

import torch
from torch import nn

from ultralytics.nn.modules import Conv
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.nn.rgbd_early import build_early_model, state_hash

VARIANTS = ('rgb', 'add', 'fixed', 'gate')
SCALES = (4, 6, 10)
CHANNELS = (128, 128, 256)  # YOLO11n backbone outputs, not neck outputs


class DepthPyramid(nn.Module):
    def __init__(self):
        super().__init__()
        widths = (1, 8, 16, 32, 64, 128)
        self.stages = nn.ModuleList([
            nn.Sequential(Conv(widths[i], widths[i], 3, 2, g=widths[i]),
                          Conv(widths[i], widths[i + 1], 1))
            for i in range(5)
        ])
        self.align = nn.ModuleList([Conv(c, out, 1) for c, out in zip(widths[3:], CHANNELS)])

    def forward(self, depth):
        outputs = []
        for i, stage in enumerate(self.stages):
            depth = stage(depth)
            if i >= 2:
                outputs.append(self.align[i - 2](depth))
        return outputs


class SpatialGate(nn.Module):
    def __init__(self, channels, hidden=16):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(2 * channels, hidden, 1), nn.ReLU())
        self.output = nn.Conv2d(hidden, 1, 1)
        # Initial gate exactly 0.5: starts from the same function as fixed fusion.
        # The output layer receives gradients on step 1; hidden layers thereafter.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, rgb, depth):
        return torch.sigmoid(self.output(self.features(torch.cat((rgb, depth), 1))))


class SpatialFusionModel(SegmentationModel):
    def _predict_once(self, x, profile=False, embed=None):
        if profile or embed:
            raise NotImplementedError('Use whole-model profiling; layer profiling/embeddings are unsupported')
        if x.ndim != 4 or x.shape[1] != 4:
            raise ValueError('Expected paired RGB/D transport tensor Bx4xHxW')
        return self.forward_modalities(x[:, :3], x[:, 3:4])

    def forward_modalities(self, rgb, depth):
        if rgb.ndim != 4 or depth.ndim != 4 or rgb.shape[1] != 3 or depth.shape[1] != 1:
            raise ValueError('Expected separate RGB Bx3xHxW and depth Bx1xHxW')
        if rgb.shape[0] != depth.shape[0] or rgb.shape[-2:] != depth.shape[-2:]:
            raise ValueError('RGB/depth geometry mismatch')
        variant = self.yaml['spatial_fusion']['variant']
        depths = self.depth_branch(depth) if variant != 'rgb' else None
        saved, x = [], rgb
        for module in self.model:
            if module.f != -1:
                x = saved[module.f] if isinstance(module.f, int) else [
                    x if j == -1 else saved[j] for j in module.f]
            x = module(x)
            neck_feature = x
            if module.i in SCALES and depths is not None:
                index = SCALES.index(module.i)
                d = depths[index]
                if x.shape != d.shape:
                    raise ValueError(f'Unaligned fusion at layer {module.i}: {x.shape} != {d.shape}')
                weight = self.gates[index](x, d) if variant == 'gate' else (0.5 if variant == 'fixed' else 1.)
                neck_feature = x + weight * d
            saved.append(neck_feature if module.i in self.save else None)
            # P3/P4 feedback is NEVER injected into the continuing RGB backbone.
            # P5 is the backbone endpoint and must feed the first neck layer.
            if module.i == 10:
                x = neck_feature
        return x


def build_spatial_model(root, data, variant, seed, preprocessing):
    if variant not in VARIANTS:
        raise ValueError(variant)
    model, report = build_early_model('rgb', seed, data['nc'], '11', 'n', 'pretrained',
                                      root / 'weights/yolo11n-seg.pt')
    common_keys = tuple(model.state_dict())
    model.__class__ = SpatialFusionModel
    if variant != 'rgb':
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 30000)
            model.depth_branch = DepthPyramid()
    if variant == 'gate':
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 40000)
            model.gates = nn.ModuleList([SpatialGate(c) for c in CHANNELS])
    common = {k: v for k, v in model.state_dict().items() if k in common_keys}
    if state_hash(common) != report['shared_rgb_state_sha256']:
        raise AssertionError('Fusion attachment changed common RGB weights')
    meta = dict(version=1, variant=variant, scales=['P3', 'P4', 'P5'],
                backbone_indices=list(SCALES), channels=list(CHANNELS), gate_hidden=16,
                rgb_input_channels=3, depth_input_channels=1,
                transport_channels=4, transport_is_early_fusion=False,
                independent_rgb_backbone=True, gate_initial=0.5,
                proto_er=False, auxiliary_loss=False,
                preprocessing=deepcopy(preprocessing))
    model.yaml.pop('rgbd_early', None)
    model.yaml.update(spatial_fusion=meta, channels=4, ch=4, input_mode='rgbd_separate_backbones')
    model.criterion = None
    report.update(architecture=meta, first_conv_shape=list(model.model[0].conv.weight.shape),
                  common_rgb_state_sha256=state_hash(common),
                  depth_state_sha256=state_hash(model.depth_branch.state_dict()) if variant != 'rgb' else None,
                  initial_state_sha256=state_hash(model.state_dict()),
                  parameters=sum(p.numel() for p in model.parameters()))
    report['added_parameters'] = report['parameters'] - report['rgb_parameters']
    return model, report
