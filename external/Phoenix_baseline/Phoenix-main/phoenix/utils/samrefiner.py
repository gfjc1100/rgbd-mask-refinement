# Portions of this file are adapted from SAMRefiner
# (https://github.com/linyq2117/SAMRefiner/blob/main/utils.py).

import torch
import numpy as np
import cv2
from torch.nn import functional as F
import math

def compute_boundary_acc(gt, mask_list):
    gt = gt.astype(np.uint8)
    mask_list = [mask.astype(np.uint8) for mask in mask_list]

    h, w = gt.shape

    min_radius = 1
    max_radius = (w+h)/300
    num_steps = 5

    mask_acc_list = [[None] * num_steps for _ in range(len(mask_list))]

    for i in range(num_steps):
        curr_radius = min_radius + int((max_radius-min_radius)/num_steps*i)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (curr_radius*2+1, curr_radius*2+1))
        boundary_region = cv2.morphologyEx(gt, cv2.MORPH_GRADIENT, kernel) > 0

        gt_in_bound = gt[boundary_region]
        num_edge_pixels = (boundary_region).sum()
        
        for mask, mask_acc in zip(mask_list, mask_acc_list):
            mask_in_bound = mask[boundary_region]
            num_mask_gd_pix = ((gt_in_bound) * (mask_in_bound) + (1-gt_in_bound) * (1-mask_in_bound)).sum()
            mask_acc[i] = num_mask_gd_pix / num_edge_pixels

    res = [sum(mask_acc)/num_steps for mask_acc in mask_acc_list]
    
    return res

def get_iu(seg, gt):
    intersection = np.count_nonzero(seg & gt)
    union = np.count_nonzero(seg | gt)
    
    return intersection, union 


def get_mask_embed(mask, img_embed):
    """Extract mask embedding

    :param mask: H x W, binary mask in numpy
    :param img_embed: 1 x c x h x w, image embedding tensor [256, 64, 64]
    :return:
        query_embed: 1 x c, mask embedding tensor
        mask_resize: 1 x 1 x h x w, the mask that is used to extract the embedding
    """
    orig_H, orig_W = mask.shape[:2]
    embed_H, embed_W = img_embed.shape[-2:]
    if orig_H >= orig_W:
        resize_W = int(embed_H * orig_W / orig_H)
        resize_H = embed_H
    else:
        resize_H = int(embed_W * orig_H / orig_W)
        resize_W = embed_W
    mask_resize = F.interpolate(mask[None, None].float().to(img_embed.device),
                size=(resize_H, resize_W), mode='nearest')
    query_embed = (img_embed[:, :, :resize_H, :resize_W] * mask_resize).sum(dim=(-2, -1)) / mask_resize.sum()
    return query_embed, mask_resize


def extract_bboxes_expand_torch(image_embeddings, mask, margin=0, img_path=None, return_boxes_only=False):
    """Compute bounding boxes from masks.
    mask: [num_instances,height, width,]. Mask pixels are either 1 or 0.

    Returns: bbox array [num_instances, (y1, x1, y2, x2)].
    """
    ori_h, ori_w = mask.shape[-2:]
    if margin > 0 and ori_h > 0 and ori_w > 0:
        embed_H, embed_W = image_embeddings.shape[-2:]
        if ori_h >= ori_w:
            resize_W = int(embed_H * ori_w / ori_h)
            resize_H = embed_H
        else:
            resize_H = int(embed_W * ori_h / ori_w)
            resize_W = embed_W
        image_embeddings_resize = image_embeddings[:, :, :resize_H, :resize_W]
        image_embeddings_resize = F.interpolate(image_embeddings_resize, size=(ori_h, ori_w), mode='bilinear')
        image_embeddings_resize = image_embeddings_resize.permute(0, 2, 3, 1)
        image_embeddings_resize = image_embeddings_resize / image_embeddings_resize.norm(dim=-1, keepdim=True)
    
    boxes = []
    box_masks = []
    areas = []
    expand_list = []
    for i in range(mask.shape[0]):
        m = mask[i, :, :]
        # Bounding box.
        coord = torch.nonzero(m)
        y_coord, x_coord = coord[:, 0], coord[:, 1]
        try:
            y1, x1 = int(y_coord.min()), int(x_coord.min())
            y2, x2 = int(y_coord.max()), int(x_coord.max())
        except:
            y1, x1 = 0, 0
            y2, x2 = 0, 0
        
        x1 = max(0, x1)
        y1 = max(0, y1)
        y2 = min(mask.shape[-2] - 1, y2)
        x2 = min(mask.shape[-1] - 1, x2)
        
        box_h = y2 - y1
        box_w = x2 - x1
        final_x1, final_x2, final_y1, final_y2 = x1, x2, y1, y2
        changed = False
        
        if box_h > 0 and box_w > 0 and margin > 0 and ori_h > 0 and ori_w > 0:
            steph = min(box_h * 0.1, 10)
            stepw = min(box_w * 0.1, 10)
            
        
            query_embed, mask_resize = get_mask_embed(m, image_embeddings)
            query_embed = query_embed / query_embed.norm(dim=-1, keepdim=True)
            sim = image_embeddings_resize @ query_embed.transpose(0, 1)
            sim = sim.squeeze()
            sim = sim > 0.5
            assert len(sim.shape) == 2, (sim.shape, m.shape, x1, x2, y1, y2, image_embeddings_resize.shape, ori_h, ori_w, query_embed.shape, img_path, mask.shape)
            
            temp_x1 = int(x1-stepw)
            
            if temp_x1 > 0 and temp_x1 < x1:
                context_area = (y2-y1) * (x1-temp_x1)
                sim_context = sim[y1:y2, temp_x1:x1]
                pos_area = sim_context.sum()
                if pos_area / context_area > margin:
                    final_x1 = temp_x1
                    changed = True
                    
            temp_x2 = int(x2+stepw)
            if temp_x2 < ori_w and temp_x2 > x2:
                context_area = (y2-y1) * (temp_x2-x2)
                sim_context = sim[y1:y2, x2:temp_x2]
                pos_area = sim_context.sum()
                if pos_area / context_area > margin:
                    final_x2 = temp_x2
                    changed = True
                    
            temp_y1 = int(y1-steph)
            if temp_y1 > 0 and temp_y1 < y1:
                context_area = (y1-temp_y1) * (x2-x1)
                sim_context = sim[temp_y1:y1, x1:x2]
                pos_area = sim_context.sum()
                if pos_area / context_area > margin:
                    final_y1 = temp_y1
                    changed = True
                    
            temp_y2 = int(y2+steph)
            if temp_y2 < ori_h and temp_y2 > y2:
                context_area = (temp_y2-y2) * (x2-x1)
                sim_context = sim[y2:temp_y2, x1:x2]
                pos_area = sim_context.sum()
                if pos_area / context_area > margin:
                    final_y2 = temp_y2
                    changed = True
                
        if changed:
            expand_list.append(1)
        else:
            expand_list.append(0)
            
        x1, x2, y1, y2 = final_x1, final_x2, final_y1, final_y2
        boxes.append(torch.tensor([x1, y1, x2, y2]))
        
        if return_boxes_only:
            continue
            
        box_mask = torch.zeros((m.shape[0], m.shape[1])).to(image_embeddings.device)
        
        box_mask[y1:y2, x1:x2] = 1
        box_masks.append(box_mask)
        areas.append(1.0*(x2-x1)*(y2-y1))
        
    boxes = torch.stack(boxes, dim=0).reshape(-1, 4).to(image_embeddings.device)
    
    if return_boxes_only:
        return boxes
    
    box_masks = torch.stack(box_masks,dim=0).to(image_embeddings.device)
    areas = torch.tensor(areas).reshape(-1).to(image_embeddings.device)
    expand_list = torch.tensor(expand_list).reshape(-1).to(image_embeddings.device)
    
    return boxes, box_masks, areas, expand_list


def extract_points_torch(pred_masks, add_neg=True, use_mask=True, gamma=1.0):
    import FastGeodis

    point_coords = []
    point_labels = []
    gaus_dt = []

    image_pt = torch.ones(pred_masks.shape[-2:]).float().unsqueeze_(0).unsqueeze_(0).to(pred_masks.device)
    v = 1e10
    # lamb = 0.0 (Euclidean) or 1.0 (Geodesic) or (0.0, 1.0) (mixture)
    lamb = 0.0
    iterations = 2
    for idx, pred_mask in enumerate(pred_masks):
        h, w = pred_mask.shape
        
        #pos point
        pred_mask_dt = FastGeodis.generalised_geodesic2d(
            image_pt, pred_mask.unsqueeze(0).unsqueeze(0), v, lamb, iterations
        )
        pred_mask_dt = pred_mask_dt.squeeze()
        
        
        pred_max_dist = pred_mask_dt.max()
        coords_y, coords_x = torch.where(pred_mask_dt == pred_max_dist)  # coords is [y, x]
        point_coords.append([coords_x[0], coords_y[0]])
        point_labels.append(1)
        
        coord = torch.nonzero(pred_mask)
        y_coord, x_coord = coord[:, 0], coord[:, 1]
        try:
            ymin, xmin = int(y_coord.min()), int(x_coord.min())
            ymax, xmax = int(y_coord.max()), int(x_coord.max())
        except:
            ymin, xmin = 0, 0
            ymax, xmax = 0, 0

        box_mask = torch.zeros_like(pred_mask).to(pred_masks.device)
        box_mask[ymin:ymax, xmin:xmax] = 1
        
        if add_neg:
            pred_mask_rev = pred_mask.clone().detach()
            
            assert pred_mask_rev.dtype == torch.uint8, "unsuitable data type {}".format(pred_mask_rev.dtype)
            assert pred_mask_rev.device == pred_mask.device
            pred_mask_rev[pred_mask_rev > 0] = 255
            pred_mask_rev = (~pred_mask_rev) / 255
            assert pred_mask_rev.max() <= 1
            
            pred_mask_dt_rev = FastGeodis.generalised_geodesic2d(
                image_pt, pred_mask_rev.unsqueeze(0).unsqueeze(0), v, lamb, iterations
            )
            pred_mask_dt_rev = pred_mask_dt_rev.squeeze()

            pred_mask_dt_rev[box_mask == 0] = 0

            pred_max_dist_rev = pred_mask_dt_rev.max()
            coords_y_neg, coords_x_neg = torch.where(pred_mask_dt_rev == pred_max_dist_rev)  # coords is [y, x]
            
            point_coords.append([coords_x_neg[0], coords_y_neg[0]])
            point_labels.append(0)
        
        if use_mask:
            pred_mask_dt_copy = pred_mask_dt.clone().detach()
            
            boxh, boxw = ymax-ymin, xmax-xmin
            mask_area = pred_mask.sum() / gamma
            mask_area = max(mask_area, 1)
            pred_max_dist = pred_mask_dt.max()
            pred_mask_dt0 = pred_mask_dt - pred_max_dist
            pred_mask_dt0 = torch.exp(-pred_mask_dt0*pred_mask_dt0/mask_area)
            pred_mask_dt0[pred_mask_dt_copy==0] = 0
            gaus_dt.append(pred_mask_dt0)
    
    point_coords = torch.tensor(point_coords).reshape(len(pred_masks),-1,2).to(pred_masks.device)
    point_labels = torch.tensor(point_labels).reshape(len(pred_masks),-1).to(pred_masks.device)
    
    if use_mask:
        gaus_dt = torch.stack(gaus_dt, dim=0).to(pred_masks.device)
        
    return point_coords, point_labels, gaus_dt


def sam_input_prepare(
    pred_masks, 
    image_embeddings, 
    resize_transform, 
    use_point=True, 
    use_box=True, 
    add_neg=True, 
    margin=0.0, 
    gamma=1.0, 
    strength=15
):
    ori_size = pred_masks.shape[-2:]
    input_dict = {}
    
    if pred_masks.ndim == 2:
        pred_masks = pred_masks.unsqueeze(0)
        
    expand_list = torch.zeros((len(pred_masks))).to(image_embeddings.device)
    if use_box:
        bboxes, box_masks, areas, expand_list = extract_bboxes_expand_torch(image_embeddings, pred_masks, margin=margin)
        input_dict['boxes'] = resize_transform.apply_boxes_torch(bboxes, ori_size)
    
    point_coords, point_labels, gaus_dt = extract_points_torch(pred_masks, add_neg=add_neg, use_mask=False, gamma=gamma)
    if use_point:
        input_dict['point_coords'] = resize_transform.apply_coords_torch(point_coords, ori_size)
        input_dict['point_labels'] = point_labels
        
    return input_dict


def extract_bboxes(mask):
    y_coord, x_coord = mask.nonzero()
    ymin, xmin = int(y_coord.min()), int(x_coord.min())
    ymax, xmax = int(y_coord.max()), int(x_coord.max())
    xmin = 0 if xmin < 0 else xmin
    ymin = 0 if ymin < 0 else ymin
    ymax = mask.shape[-2] - 1 if ymax >= mask.shape[-2] else ymax
    xmax = mask.shape[-1] - 1 if xmax >= mask.shape[-1] else xmax
    return [xmin, ymin, xmax, ymax]
    
    

def merge_regions(num_labels, stats, centroids, mask):
    if num_labels <= 1:
        return num_labels, stats, None
    region_mask = mask.copy()
    region_mapid = {}
    
    for i in range(num_labels):
        x1, y1, w1, h1, area1 = stats[i]
        x2 = x1 + w1
        y2 = y1 + h1
        
        if np.sum(region_mask==i+1) < 5:
            region_mask[region_mask==i+1] = 0
            region_mapid[i+1] = 0
        else:
            region_mapid[i+1] = i + 1
    
    for i in range(num_labels):
        tidi = region_mapid[i+1]
        if tidi == 0:
            continue
        xi1, yi1, xi2, yi2 = extract_bboxes((region_mask==tidi).astype(np.uint8))
        box_areai = (xi2-xi1+1)*(yi2-yi1+1)
        mask_areai = np.sum(region_mask==tidi)
        for j in range(i+1, num_labels):
            tidj = region_mapid[j+1]
            if tidj == 0:
                continue
            if tidi == tidj:
                continue
            xj1, yj1, xj2, yj2 = extract_bboxes((region_mask==tidj).astype(np.uint8))
            box_areaj = (xj2-xj1+1)*(yj2-yj1+1)
            mask_areaj = np.sum(region_mask==tidj)

            x1_merge = min(xi1, xj1)
            x2_merge = max(xi2, xj2)
            y1_merge = min(yi1, yj1)
            y2_merge = max(yi2, yj2)
            area_merge = (x2_merge - x1_merge) * (y2_merge - y1_merge)
            
            
            if box_areai + box_areaj > area_merge * 0.5 and (mask_areai+mask_areaj)/area_merge > min(0.5, min(mask_areai/box_areai, mask_areaj/box_areaj)-0.1):
                
                region_mask[region_mask==tidj] = tidi
                region_mapid[tidj] = tidi
                
                region_mapid[tidj] = tidi
                
                xi1, yi1, xi2, yi2 = extract_bboxes((region_mask==tidi).astype(np.uint8))
                box_areai = (xi2-xi1+1)*(yi2-yi1+1)
                mask_areai = np.sum(region_mask==tidi)
                for kid in region_mapid.keys():
                    if region_mapid[kid] == tidj:
                        region_mapid[kid] = tidi
    
    merge_regionid = np.unique(region_mask)
    merge_regionid = list(merge_regionid)
    if 0 in merge_regionid:
        merge_regionid.remove(0)
    
    
    num_labels_merge = len(merge_regionid)
    stats_merge = []
    mask_merge = []
    for mid in merge_regionid:
        if mid == 0:
            continue
        m = region_mask == mid
        mask_merge.append(m)
        boxes = extract_bboxes(m.astype(np.uint8))
        x1, y1, x2, y2 = boxes
        stats_merge.append([x1, y1, x2-x1+1, y2-y1+1, (x2-x1)*(y2-y1)])
    return num_labels_merge, stats_merge, mask_merge#region_mapid


def db_eval_boundary(annotation, segmentation, void_pixels=None, bound_th=0.008):
    assert annotation.shape == segmentation.shape
    if void_pixels is not None:
        assert annotation.shape == void_pixels.shape
    if annotation.ndim == 3:
        n_frames = annotation.shape[0]
        f_res = np.zeros(n_frames)
        for frame_id in range(n_frames):
            void_pixels_frame = None if void_pixels is None else void_pixels[frame_id, :, :, ]
            f_res[frame_id] = f_measure(segmentation[frame_id, :, :, ], annotation[frame_id, :, :], void_pixels_frame, bound_th=bound_th)
    elif annotation.ndim == 2:
        f_res = f_measure(segmentation, annotation, void_pixels, bound_th=bound_th)
    else:
        raise ValueError(f'db_eval_boundary does not support tensors with {annotation.ndim} dimensions')
    return f_res


def f_measure(foreground_mask, gt_mask, void_pixels=None, bound_th=0.008):
    """
    This implementation is based on https://github.com/davisvideochallenge/davis2017-evaluation/blob/master/davis2017/metrics.py
    
    Compute mean,recall and decay from per-frame evaluation.
    Calculates precision/recall for boundaries between foreground_mask and
    gt_mask using morphological operators to speed it up.

    Arguments:
        foreground_mask (ndarray): binary segmentation image.
        gt_mask         (ndarray): binary annotated image.
        void_pixels     (ndarray): optional mask with void pixels

    Returns:
        F (float): boundaries F-measure
    """
    assert np.atleast_3d(foreground_mask).shape[2] == 1
    if void_pixels is not None:
        void_pixels = void_pixels.astype(bool)
    else:
        void_pixels = np.zeros_like(foreground_mask).astype(bool)

    bound_pix = bound_th if bound_th >= 1 else \
        np.ceil(bound_th * np.linalg.norm(foreground_mask.shape))

    # Get the pixel boundaries of both masks
    fg_boundary = _seg2bmap(foreground_mask * np.logical_not(void_pixels))
    gt_boundary = _seg2bmap(gt_mask * np.logical_not(void_pixels))

    from skimage.morphology import disk

    # fg_dil = binary_dilation(fg_boundary, disk(bound_pix))
    fg_dil = cv2.dilate(fg_boundary.astype(np.uint8), disk(bound_pix).astype(np.uint8))
    # gt_dil = binary_dilation(gt_boundary, disk(bound_pix))
    gt_dil = cv2.dilate(gt_boundary.astype(np.uint8), disk(bound_pix).astype(np.uint8))

    # Get the intersection
    gt_match = gt_boundary * fg_dil
    fg_match = fg_boundary * gt_dil

    # Area of the intersection
    n_fg = np.sum(fg_boundary)
    n_gt = np.sum(gt_boundary)

    # % Compute precision and recall
    if n_fg == 0 and n_gt > 0:
        precision = 1
        recall = 0
    elif n_fg > 0 and n_gt == 0:
        precision = 0
        recall = 1
    elif n_fg == 0 and n_gt == 0:
        precision = 1
        recall = 1
    else:
        precision = np.sum(fg_match) / float(n_fg)
        recall = np.sum(gt_match) / float(n_gt)

    # Compute F measure
    if precision + recall == 0:
        F = 0
    else:
        F = 2 * precision * recall / (precision + recall)

    return F


def _seg2bmap(seg, width=None, height=None):
    """
    This implementation is based on https://github.com/davisvideochallenge/davis2017-evaluation/blob/master/davis2017/metrics.py
    
    From a segmentation, compute a binary boundary map with 1 pixel wide
    boundaries.  The boundary pixels are offset by 1/2 pixel towards the
    origin from the actual segment boundary.
    Arguments:
        seg     : Segments labeled from 1..k.
        width	  :	Width of desired bmap  <= seg.shape[1]
        height  :	Height of desired bmap <= seg.shape[0]
    Returns:
        bmap (ndarray):	Binary boundary map.
     David Martin <dmartin@eecs.berkeley.edu>
     January 2003
    """

    seg = seg.astype(bool)
    seg[seg > 0] = 1

    assert np.atleast_3d(seg).shape[2] == 1

    width = seg.shape[1] if width is None else width
    height = seg.shape[0] if height is None else height

    h, w = seg.shape[:2]

    ar1 = float(width) / float(height)
    ar2 = float(w) / float(h)

    assert not (
        width > w | height > h | abs(ar1 - ar2) > 0.01
    ), "Can" "t convert %dx%d seg to %dx%d bmap." % (w, h, width, height)

    e = np.zeros_like(seg)
    s = np.zeros_like(seg)
    se = np.zeros_like(seg)

    e[:, :-1] = seg[:, 1:]
    s[:-1, :] = seg[1:, :]
    se[:-1, :-1] = seg[1:, 1:]

    b = seg ^ e | seg ^ s | seg ^ se
    b[-1, :] = seg[-1, :] ^ e[-1, :]
    b[:, -1] = seg[:, -1] ^ s[:, -1]
    b[-1, -1] = 0

    if w == width and h == height:
        bmap = b
    else:
        bmap = np.zeros((height, width))
        for x in range(w):
            for y in range(h):
                if b[y, x]:
                    j = 1 + math.floor((y - 1) + height / h)
                    i = 1 + math.floor((x - 1) + width / h)
                    bmap[j, i] = 1

    return bmap
