# Copyright (c) OpenMMLab. All rights reserved.
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from mmdet.registry import MODELS
from mmdet.structures.bbox import bbox2roi
from mmdet.models.roi_heads import StandardRoIHead
from mmengine.structures import InstanceData
from mmdet.structures.mask import PolygonMasks
from cfdet.methods.builder import OVD
from mmcv.ops import bbox_overlaps
from .utils import get_normed_boxes
from scipy.optimize import linear_sum_assignment
from segment_anything import sam_model_registry, SamPredictor
from utils_sam.sam_predictor_with_buffer import SamPredictorBuffer

@MODELS.register_module()
class OVDStandardRoIHead(StandardRoIHead):
    def __init__(self, clip_cfg=None, ovd_cfg=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if clip_cfg is None:
            self.clip = None
        else:
            self.clip = MODELS.build(clip_cfg)
        if ovd_cfg is not None:
            for k, v in ovd_cfg.items():
                # self.register_module(k, OVD.build(v))   # not supported in pt1.8.1
                setattr(self, k, OVD.build(v))

        # sam config
        sam_checkpoint = "checkpoints/sam_vit_h_4b8939.pth"
        model_type = "vit_h"
        sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
        sam = sam.to(device="cuda")
        for param in sam.parameters():
            param.requires_grad = False

        self.sam = SamPredictorBuffer(sam)

        # for name, param in sam.named_parameters():
        #     print(name, param.requires_grad)

    def _bbox_forward(self, x, rois):  # roi train and test
        # TODO: a more flexible way to decide which feature maps to use
        bbox_feats = self.bbox_roi_extractor(
            x[:self.bbox_roi_extractor.num_inputs], rois)
        if self.with_shared_head:
            bbox_feats = self.shared_head(bbox_feats)
        cls_score, bbox_pred = self.bbox_head(bbox_feats, self.clip)  # forward

        bbox_results = dict(
            cls_score=cls_score, bbox_pred=bbox_pred, bbox_feats=bbox_feats)
        return bbox_results

    def mask_to_polygons(self, mask):
        # cv2.RETR_CCOMP flag retrieves all the contours and arranges them to a 2-level
        # hierarchy. External contours (boundary) of the object are placed in hierarchy-1.
        # Internal contours (holes) are placed in hierarchy-2.
        # cv2.CHAIN_APPROX_NONE flag gets vertices of polygons from contours.
        mask = np.ascontiguousarray(mask)  # some versions of cv2 does not support incontiguous arr
        res = cv2.findContours(mask.astype("uint8"), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        hierarchy = res[-1]
        if hierarchy is None:  # empty mask
            return [], False
        has_holes = (hierarchy.reshape(-1, 4)[:, 3] >= 0).sum() > 0
        res = res[-2]
        res = [x.flatten() for x in res]
        # These coordinates from OpenCV are integers in range [0, W-1 or H-1].
        # We add 0.5 to turn them into real-value coordinate space. A better solution
        # would be to first +0.5 and then dilate the returned polygon by 0.5.
        res = [x + 0.5 for x in res if len(x) >= 6]
        return res, has_holes

    def pseudo_box_refinement(self, pgt_boxes, image, file_name):
        bitmasks_per_image = []
        for i, pgt_box in enumerate(pgt_boxes):
            if len(pgt_box.shape) == 1:
                pgt_box = pgt_box.unsqueeze(0)
            center_x = (pgt_box[:, 0] + pgt_box[:, 2]) / 2
            center_y = (pgt_box[:, 1] + pgt_box[:, 3]) / 2
            width = pgt_box[:, 2] - pgt_box[:, 0]
            height = pgt_box[:, 3] - pgt_box[:, 1]
            width *= 1.1
            height *= 1.1
            # width *= 1.0
            # height *= 1.0
            new_x1 = center_x - width / 2
            new_y1 = center_y - height / 2
            new_x2 = center_x + width / 2
            new_y2 = center_y + height / 2
            x1 = new_x1.clamp(min=0, max=image.shape[-1])
            y1 = new_y1.clamp(min=0, max=image.shape[-2])
            x2 = new_x2.clamp(min=0, max=image.shape[-1])
            y2 = new_y2.clamp(min=0, max=image.shape[-2])
            input_boxes = torch.stack((x1, y1, x2, y2), dim=-1)
            transformed_boxes = self.sam.transform.apply_boxes_torch(input_boxes, image.shape[-2:])
            self.sam.set_image(
                image.cpu().clone().numpy().astype(np.uint8).transpose(1, 2, 0),
                image_format="BGR",
                file_name=file_name,
            )
            bitmasks, mask_scores, _ = self.sam.predict_torch(
                point_coords=None,
                point_labels=None,
                boxes=transformed_boxes,
                multimask_output=False,
                file_name=file_name,
            )
            bitmasks = bitmasks.squeeze(1)
            # mask_scores = mask_scores.squeeze(1)
            bitmasks_per_image.append(bitmasks)

        try:
            polygons_masks_per_image = [PolygonMasks(polygons_masks, image.shape[-2], image.shape[-1]) for polygons_masks in polygons_masks_per_image]
            new_pgt_boxes = [polygons_masks.get_bboxes(dst_type='hbox').tensor.to(self.sam.device) for polygons_masks in
                         polygons_masks_per_image]
            new_pgt_boxes = torch.cat(new_pgt_boxes, dim=0)
        except:
            new_pgt_boxes = pgt_boxes

        return new_pgt_boxes, bitmasks_per_image

    def crop_and_resize_masks(self, bitmasks, boxes, out_size=(14, 14), tau: float = 1.0, mode="bilinear"):
        N, H, W = bitmasks.shape
        device = bitmasks.device

        # 将 mask 调整为 [N,1,H,W] 以便 grid_sample
        masks = bitmasks.unsqueeze(1).float()

        # 构造 RoI 格式 (batch_idx, x1, y1, x2, y2)
        boxes = boxes.clone()
        boxes[:, 0::2] = boxes[:, 0::2].clamp(min=0, max=W - 1)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(min=0, max=H - 1)
        roi = torch.cat([torch.arange(N, device=device).float().unsqueeze(1), boxes], dim=1)

        # 用 RoI Align 保留 soft mask
        masks_resized = self.roi_align_soft(masks, roi, out_size, mode=mode)

        # 经过温度缩放，保持 soft 概率
        if tau != 1.0:
            masks_resized = torch.sigmoid(torch.logit(masks_resized.clamp(1e-6, 1 - 1e-6)) / tau)

        full_mask = torch.ones(1, 1, out_size[0], out_size[1], device=device)
        masks_resized = torch.cat([masks_resized, full_mask], dim=0)  # [N+1,1,H,W]

        return masks_resized

    def roi_align_soft(self, masks, roi, out_size, mode="bilinear"):
        """
        使用 grid_sample 实现 soft RoI Align
        """
        from torchvision.ops import roi_align
        return roi_align(masks, roi, output_size=out_size, spatial_scale=1.0, sampling_ratio=-1, aligned=True)

    def run_ovd(self, x, batch_data_samples, rpn_results_list, ovd_name, batch_inputs,
                *args, **kwargs):
        self.sam.reset_buffer()
        ovd_method = getattr(self, ovd_name)
        zs_weight = self.bbox_head.cls_embeddings  # (80, 512)
        rpn_top_topk_proposals = list(map(ovd_method.obtain_top32_proposal, rpn_results_list))
        rpn_rois = bbox2roi([res.bboxes for res in rpn_top_topk_proposals])
        num_proposal_per_image = [res.bboxes.shape[0] for res in rpn_top_topk_proposals]
        rpn_bbox_feats = self.bbox_roi_extractor(
            x[:self.bbox_roi_extractor.num_inputs], rpn_rois)
        if self.with_shared_head:
            bbox_feats = self.shared_head(rpn_bbox_feats)
        rpn_region_embeddings = self.bbox_head.vision_to_language(bbox_feats)
        proj_region = rpn_region_embeddings.split(num_proposal_per_image, dim=0)
        targets = list(v.get('tags')[0] for v in batch_data_samples)
        file_names = list(v.get('img_path') for v in batch_data_samples)
        sampling_results_list = []
        all_masks_resized = []
        for ii, (proj_r, target, res, batch_data_sample, batch_input, file_name) in \
                enumerate(
                    zip(proj_region, targets, rpn_top_topk_proposals, batch_data_samples, batch_inputs, file_names)):
            res_box = res.bboxes
            image_boxes = batch_data_sample.gt_instances.bboxes
            metainfo = batch_data_sample.metainfo
            proj_r = self.bbox_head.get_cls_feats(proj_r, self.clip).permute(1, 0)  # [32, 512]
            target_ids = target
            similarity_for_img = torch.mm(zs_weight, proj_r)
            norm_similarity_for_img = similarity_for_img - similarity_for_img.min()
            ot_similarity = torch.zeros(int(len(target_ids)), proj_r.size()[1]).to(zs_weight.device)
            for i, ind in enumerate(target_ids):
                ot_similarity[i] = norm_similarity_for_img[ind]
            distance_for_ot = -ot_similarity
            x_s, y_s = linear_sum_assignment(distance_for_ot.detach().cpu())
            assigned_boxes = torch.cat([res_box[yy_s].unsqueeze(0) for yy_s in y_s], dim=0)

            assigned_boxes, bitmasks_per_image = self.pseudo_box_refinement(assigned_boxes, batch_input, file_name)

            bitmasks_single = torch.cat(bitmasks_per_image, dim=0)  # [N,H_img,W_img]
            masks_resized = self.crop_and_resize_masks(
                bitmasks_single.to(zs_weight.device),
                assigned_boxes.to(zs_weight.device),
                out_size=(14, 14), tau=0.5
            )  # [N+1,1,H,W]
            all_masks_resized.append(masks_resized)

            bboxes = torch.cat([assigned_boxes, image_boxes], dim=0)
            normed_boxes = get_normed_boxes(bboxes, image_boxes[0])
            metainfo.update(normed_boxes=normed_boxes)
            sampling_results_list.append(InstanceData(bboxes=bboxes, metainfo=metainfo))

        if isinstance(sampling_results_list[0], InstanceData):
            rois = bbox2roi([res.bboxes for res in sampling_results_list])
        else:
            sampling_results_list_ = []
            bboxes = []
            for sampling_results in sampling_results_list:
                bboxes.append(torch.cat([res.bboxes for res in sampling_results]))
                sampling_results_list_ += sampling_results
            rois = bbox2roi(bboxes)
            sampling_results_list = sampling_results_list_

        bbox_feats = self.bbox_roi_extractor(
            x[:self.bbox_roi_extractor.num_inputs], rois)

        all_masks_resized = torch.cat(all_masks_resized, dim=0)
        bbox_feats_masks = bbox_feats * all_masks_resized


        if self.with_shared_head:
            bbox_feats = self.shared_head(bbox_feats)
            bbox_feats_masks = self.shared_head(bbox_feats_masks)

        region_embeddings = self.bbox_head.vision_to_language(bbox_feats)
        region_embeddings_fg = self.bbox_head.vision_to_language(bbox_feats_masks)

        losses = {}
        losses.update(distill_loss=self.distill_loss(region_embeddings, region_embeddings_fg))
        losses.update(ovd_method.get_losses(region_embeddings, sampling_results_list, self.clip, batch_inputs))

        return losses

    def distill_loss(self, f_roi, f_fg, normalize=True, reduction="mean"):
        if normalize:
            f_roi = F.normalize(f_roi, dim=-1)
            f_fg = F.normalize(f_fg, dim=-1)
        loss = F.l1_loss(f_roi, f_fg, reduction=reduction)
        return loss
