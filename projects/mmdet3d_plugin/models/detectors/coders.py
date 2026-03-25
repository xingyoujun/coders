import copy
import os
import math
import torch
import torch.nn.functional as F
import mmcv
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image

from mmcv.runner import force_fp32, auto_fp16
from mmdet.models import DETECTORS
from mmdet3d.core import bbox3d2result
from mmdet3d.models.detectors.mvx_two_stage import MVXTwoStageDetector
from projects.mmdet3d_plugin.models.utils.grid_mask import GridMask
from projects.mmdet3d_plugin.core.bbox.util import cross_product

@DETECTORS.register_module()
class Coders(MVXTwoStageDetector):
    def __init__(self,
                 use_grid_mask=False,
                 pts_voxel_layer=None,
                 pts_voxel_encoder=None,
                 pts_middle_encoder=None,
                 pts_fusion_layer=None,
                 img_backbone=None,
                 pts_backbone=None,
                 img_neck=None,
                 pts_neck=None,
                 pts_bbox_head=None,
                 img_2d_head=None,
                 img_roi_head=None,
                 img_rpn_head=None,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None):
        super(Coders, self).__init__(pts_voxel_layer, pts_voxel_encoder,
                             pts_middle_encoder, pts_fusion_layer,
                             img_backbone, pts_backbone, img_neck, pts_neck,
                             pts_bbox_head, img_roi_head, img_rpn_head,
                             train_cfg, test_cfg, pretrained)
        self.grid_mask = GridMask(True, True, rotate=1, offset=False, ratio=0.5, mode=1, prob=0.7)
        self.use_grid_mask = use_grid_mask

        self.tp55 = [0] * 16
        self.tp52 = [0] * 16
        self.iou25 = [0] * 16
        self.iou50 = [0] * 16
        self.iou75 = [0] * 16
        self.all = [0] * 16
        self.error = [0] * 16

        self.vis_count = 0
        self.color_map = ['lightcoral', 'red', 'chocolate', 'goldenrod', 'orange', 'y', 'olivedrab', 'palegreen', 'forestgreen', 'dimgray', 'deepskyblue', 'slateblue', 'blueviolet', 'magenta', 'pink', 'tomato']
        # self._color_map = ['indianred', 'darkred', 'saddlebrown', 'darkgoldenrod', 'darkorange', 'olive', 'darkolivegreen', 'darkseagreen', 'darkgreen', 'black', 'steelblue', 'darkslateblue', 'indigo', 'darkmagenta', 'hotpink', 'orangered']

        self.inference_single_mode = False

    def extract_img_feat(self, img, img_metas):
        """
        Extract features of images.
        """
        if isinstance(img, list):
            img = torch.stack(img, dim=0)

        B = img.size(0)
        if img is not None:
            input_shape = img.shape[-2:]
            for img_meta in img_metas:
                img_meta.update(input_shape=input_shape)
            if img.dim() == 5:
                if img.size(0) == 1 and img.size(1) != 1:
                    img.squeeze_()
                else:
                    B, N, C, H, W = img.size()
                    img = img.view(B * N, C, H, W)
            if self.use_grid_mask:
                img = self.grid_mask(img)
            img_feats = self.img_backbone(img)
            if isinstance(img_feats, dict):
                img_feats = list(img_feats.values())
        else:
            return None
        if self.with_img_neck:
            img_feats = self.img_neck(img_feats)
        img_feats_reshaped = []
        for img_feat in img_feats:
            BN, C, H, W = img_feat.size()
            img_feats_reshaped.append(img_feat.view(B, int(BN / B), C, H, W))
        return img_feats_reshaped

    @auto_fp16(apply_to=('img'), out_fp32=True)
    def extract_feat(self, img, img_metas):
        """
        Extract features from images and points.
        """
        img_feats = self.extract_img_feat(img, img_metas)
        return img_feats

    def forward_pts_train(self,
                          pts_feats,
                          gt_bboxes_3d,
                          gt_labels_3d,
                          gt_parts_3d,
                          gt_embeddings,
                          part_bboxes_3d,
                          part_labels_3d,
                          part_embeddings,
                          img_metas,
                          gt_bboxes_ignore=None):
        """
        Forward function for point cloud branch.
        """
        outs = self.pts_bbox_head(pts_feats, img_metas)
        loss_inputs = [gt_bboxes_3d, gt_labels_3d, gt_parts_3d, gt_embeddings, part_bboxes_3d, part_labels_3d, part_embeddings, outs, img_metas]
        losses = self.pts_bbox_head.loss(*loss_inputs)

        return losses

    @force_fp32(apply_to=('img', 'points'))
    def forward(self, return_loss=True, **kwargs):
        """
        Calls either forward_train or forward_test depending on whether return_loss=True.
        """
        if return_loss:
            return self.forward_train(**kwargs)
        else:
            return self.forward_test(**kwargs)

    def forward_train(self,
                      img_metas=None,
                      gt_bboxes_2d=None,
                      gt_bboxes_3d=None,
                      gt_labels_2d=None,
                      gt_labels_3d=None,
                      gt_parts_3d=None,
                      gt_embeddings=None,
                      part_bboxes_3d=None,
                      part_labels_3d=None,
                      part_embeddings=None,
                      gt_voxels=None,
                      img=None,
                      gt_bboxes_ignore=None,
                      mask=None):
        """
        Forward training function.
        """
        img_feats = self.extract_feat(img=img, img_metas=img_metas)
        losses = dict()
        
        losses_pts = self.forward_pts_train(img_feats, gt_bboxes_3d, gt_labels_3d, gt_parts_3d, gt_embeddings, part_bboxes_3d, part_labels_3d, part_embeddings, img_metas, gt_bboxes_ignore)
        losses.update(losses_pts)

        return losses
  
    def forward_test(self, img_metas, img=None, **kwargs):
        for var, name in [(img_metas, 'img_metas')]:
            if not isinstance(var, list):
                raise TypeError('{} must be a list, but got {}'.format(
                    name, type(var)))
        img = [img] if img is None else img
        return self.simple_test(img_metas[0], img[0], **kwargs)

    def simple_test_pts(self, x, img_metas, rescale=False, gt_bboxes_3d=None, gt_labels_3d=None, gt_parts_3d=None, gt_embeddings=None, part_bboxes_3d=None, part_labels_3d=None, part_embeddings=None, gt_voxels=None):
        """
        Test function of point cloud branch.
        """
        outs = self.pts_bbox_head(x, img_metas)
        
        all_part_scores = outs['all_part_scores']
        all_embedding_preds = outs['all_embedding_preds']
        all_parts_preds = outs['all_parts_preds']
        all_part_embedding_preds = outs['all_part_embedding_preds']

        bbox_list = self.pts_bbox_head.get_bboxes(
            outs, img_metas, rescale=rescale)

        bbox_results = [
            bbox3d2result(bboxes, scores, labels)
            for bboxes, scores, labels, _ in bbox_list
        ]

        intrinsics = img_metas[0]['intrinsics']
        bf = img_metas[0]['intrinsics'][0][0][0] * img_metas[0]['interocular_distance']
        cam_k = np.linalg.inv(np.asarray(img_metas[0]['intrinsics'][0]))[:3, :3]

        scores = bbox_list[0][1]
        masks = bbox_list[0][-1]
        parts_score = all_part_scores[-1][0][masks].sigmoid()
        pred_part_label = torch.argmax(parts_score, dim=1)

        parts_preds = all_parts_preds[-1][0][masks]
        embedding_preds = all_embedding_preds[-1][0][masks]
        part_embedding_preds = all_part_embedding_preds[-1][0][masks]

        pred_class = bbox_results[0]['labels_3d']
        pred_uvd = bbox_results[0]['boxes_3d'].gravity_center.cpu().numpy()
        pred_dims = bbox_results[0]['boxes_3d'].tensor[:, 3:6].cpu().numpy()
        part_uvd = parts_preds[:, 0:3].cpu().numpy()
        part_dim = parts_preds[:, 3:6].cpu().numpy()

        uvd = pred_uvd.copy()
        uvd[:, 2] = bf / uvd[:, 2]
        uvd[:, :2] = uvd[:, :2] * uvd[:, 2:3]
        pred_center = np.dot(cam_k, uvd.T).T
        
        part_uvd[:, :2] = pred_uvd[:, :2] + part_uvd[:, :2]
        part_uvd[:, 2] = bf / part_uvd[:, 2]
        part_uvd[:, :2] = part_uvd[:, :2] * part_uvd[:, 2:3]
        part_center = np.dot(cam_k, part_uvd.T).T
        
        pred_x_raw = bbox_results[0]['boxes_3d'].tensor[:, 6:9]
        pred_y_raw = bbox_results[0]['boxes_3d'].tensor[:, 9:12]
        pred_z_raw = bbox_results[0]['boxes_3d'].tensor[:, 12:15]
        pred_matrix = torch.cat((pred_x_raw.view(-1, 3, 1), pred_y_raw.view(-1, 3, 1), pred_z_raw.view(-1, 3, 1)), 2).cpu().numpy()

        if self.inference_single_mode:
            return scores, pred_class, pred_center, pred_dims, pred_matrix, pred_part_label, part_center, part_dim, embedding_preds, part_embedding_preds

        gt_bboxes_3d = gt_bboxes_3d[0]
        gt_labels_3d = gt_labels_3d[0]
        gt_parts_3d = gt_parts_3d[0]
        
        gt_center = gt_bboxes_3d[0].gravity_center.cpu().numpy()
        gt_dims = gt_bboxes_3d[0].tensor[:, 3:6].cpu().numpy()
        gt_part_res = gt_bboxes_3d[0].tensor[:, 15:18].cpu().numpy()
        gt_part_dim = gt_bboxes_3d[0].tensor[:, 18:21].cpu().numpy()
        
        gt_x_raw = gt_bboxes_3d[0].tensor[:, 6:9]
        gt_y_raw = gt_bboxes_3d[0].tensor[:, 9:12]
        
        x = F.normalize(gt_x_raw, p=2, dim=1)
        z = cross_product(x, gt_y_raw)
        z = F.normalize(z, p=2, dim=1)
        y = cross_product(z, x)
        gt_matrix = torch.cat((x.view(-1, 3, 1), y.view(-1, 3, 1), z.view(-1, 3, 1)), 2).cpu().numpy()

        base_corners = np.array([[1,0,1], [1,1,1], [0,1,1], [0,0,1],
                                    [1,0,0], [1,1,0], [0,1,0], [0,0,0]], dtype=np.float32) - 0.5

        for i in range(gt_center.shape[0]):
            gt_label = int(gt_labels_3d[0][i].item())
            self.all[gt_label] += 1
            
            gt_kpts = np.dot(gt_matrix[i], (base_corners * gt_dims[i]).T).T + gt_center[i]
            bbox_1_min, bbox_1_max = np.amin(gt_kpts, axis=0), np.amax(gt_kpts, axis=0)
            
            for j in range(pred_center.shape[0]):
                dis_error = np.linalg.norm(gt_center[i] - pred_center[j])
                if dis_error <= 5:
                    rot_error = abs(math.acos((np.trace(np.dot(np.linalg.inv(gt_matrix[i]),pred_matrix[j]))-1)/2)) 
                    rot_error = math.degrees(rot_error)
                    if rot_error <= 5:
                        self.tp55[gt_label] += 1
                        if dis_error <= 2:
                            self.tp52[gt_label] += 1
                    
                    pred_kpts = np.dot(pred_matrix[j], (base_corners * pred_dims[j]).T).T + pred_center[j]
                    bbox_2_min, bbox_2_max = np.amin(pred_kpts, axis=0), np.amax(pred_kpts, axis=0)
                    
                    overlap_min = np.maximum(bbox_1_min, bbox_2_min)
                    overlap_max = np.minimum(bbox_1_max, bbox_2_max)
                    
                    if np.amin(overlap_max - overlap_min) < 0:
                        intersections = 0
                    else:
                        intersections = np.prod(overlap_max - overlap_min)
                        
                    union = np.prod(bbox_1_max - bbox_1_min) + np.prod(bbox_2_max - bbox_2_min) - intersections
                    overlaps = intersections / union if union > 0 else 0
                    
                    if overlaps >= 0.25:
                        self.iou25[gt_label] += 1
                        if overlaps >= 0.5:
                            self.iou50[gt_label] += 1
                            if overlaps >= 0.75:
                                self.iou75[gt_label] += 1
                    
                    if gt_label != int(pred_class[j].item()):
                        self.error[gt_label] += 1
                    break
        
        vis_num = getattr(self, 'vis_num', 0)
        if vis_num and self.vis_count < vis_num:
            self.vis_count += 1

            fig, axes = plt.subplots(1, 3, figsize=(18, 4), dpi=200)
            for ax in axes:
                ax.axis('off')
                # ax.set_xlim(0, 960)
                # ax.set_ylim(600, 0)

            ori_img = img_metas[0]['ori_img'][0][..., [2, 1, 0]]
            pil_image = Image.fromarray(np.uint8(ori_img)).resize((960, 600))
            img_to_show = np.array(pil_image) / 255.0

            for ax in axes:
                ax.imshow(img_to_show)

            for i in range(gt_center.shape[0]):
                color = self.color_map[gt_labels_3d[0][i]]
                keypoints = np.array([[1,0,1], [1,1,1], [0,1,1], [0,0,1],
                                        [1,0,0], [1,1,0], [0,1,0], [0,0,0]], np.float32)

                keypoints -= 0.5
                part_keypoint = keypoints.copy()
                keypoints *= gt_dims[i]
                keypoints = np.dot(gt_matrix[i], keypoints.T[:]).T[:]
                keypoints += gt_center[i]
                
                if gt_parts_3d[0][i] == 1:
                    part_keypoint *= gt_part_dim[i]
                    part_keypoint = np.dot(gt_matrix[i], part_keypoint.T[:]).T[:]
                    part_keypoint = part_keypoint + gt_center[i] + gt_part_res[i]
                    part_keypoint = np.dot(intrinsics[0][:3, :3], part_keypoint.T[:])
                    part_keypoint = part_keypoint[:2] / part_keypoint[-1]

                    axes[1].plot(part_keypoint[0, [0,1,2,3,0]], part_keypoint[1, [0,1,2,3,0]], marker='.', color='white')
                    axes[1].plot(part_keypoint[0, [4,5,6,7,4]], part_keypoint[1, [4,5,6,7,4]], marker='.', color='white')
                    for j in range(4):
                        axes[1].plot(part_keypoint[0, [j,j+4]], part_keypoint[1, [j,j+4]], marker='.', color='white')

                keypoints = np.dot(intrinsics[0][:3, :3], keypoints.T[:])
                keypoints = keypoints[:2] / keypoints[-1]

                axes[1].plot(keypoints[0, [0,1,2,3,0]], keypoints[1, [0,1,2,3,0]], marker='.', color=color, linewidth=1, markersize='1')
                axes[1].plot(keypoints[0, [4,5,6,7,4]], keypoints[1, [4,5,6,7,4]], marker='.', color=color, linewidth=1, markersize='1')
                for j in range(4):
                    axes[1].plot(keypoints[0, [j,j+4]], keypoints[1, [j,j+4]], marker='.', color=color, linewidth=1, markersize='1')
            
            for i in range(pred_center.shape[0]):
                color = self.color_map[pred_class[i]]
                keypoints = np.array([[1,0,1], [1,1,1], [0,1,1], [0,0,1],
                                        [1,0,0], [1,1,0], [0,1,0], [0,0,0]], np.float32)

                keypoints -= 0.5
                part_keypoint = keypoints.copy()
                keypoints *= pred_dims[i]
                keypoints = np.dot(pred_matrix[i], keypoints.T[:]).T[:]
                keypoints += pred_center[i]

                if pred_part_label[i] == 1:
                    part_keypoint *= part_dim[i]
                    part_keypoint = np.dot(pred_matrix[i], part_keypoint.T[:]).T[:]
                    part_keypoint = part_keypoint + part_center[i]
                    part_keypoint = np.dot(intrinsics[0][:3, :3], part_keypoint.T[:])
                    part_keypoint = part_keypoint[:2] / part_keypoint[-1]

                    axes[2].plot(part_keypoint[0, [0,1,2,3,0]], part_keypoint[1, [0,1,2,3,0]], marker='.', color='white')
                    axes[2].plot(part_keypoint[0, [4,5,6,7,4]], part_keypoint[1, [4,5,6,7,4]], marker='.', color='white')
                    for j in range(4):
                        axes[2].plot(part_keypoint[0, [j,j+4]], part_keypoint[1, [j,j+4]], marker='.', color='white')

                keypoints = np.dot(intrinsics[0][:3, :3], keypoints.T[:])
                keypoints = keypoints[:2] / keypoints[-1]

                axes[2].plot(keypoints[0, [0,1,2,3,0]], keypoints[1, [0,1,2,3,0]], marker='.', color='red', linewidth=1, markersize='1')
                axes[2].plot(keypoints[0, [4,5,6,7,4]], keypoints[1, [4,5,6,7,4]], marker='.', color=color, linewidth=1, markersize='1')
                for j in range(4):
                    axes[2].plot(keypoints[0, [j,j+4]], keypoints[1, [j,j+4]], marker='.', color='black', linewidth=1, markersize='1')

            work_dir = getattr(self, 'work_dir', 'vis_output')
            vis_dir = os.path.join(work_dir, "vis_output")
            os.makedirs(vis_dir, exist_ok=True)
            fig.savefig(f"{vis_dir}/vis_{self.vis_count}.png", bbox_inches='tight', pad_inches=0.02)
            print(f"Saved visualization to {vis_dir}/vis_{self.vis_count}.png")
            if self.vis_count >= vis_num:
                print(f"Generated {vis_num} visualization images.")

            plt.close()

        return bbox_results

    def simple_test(self, img_metas, img=None, rescale=False, gt_bboxes_2d=None, gt_bboxes_3d=None, gt_labels_2d=None, gt_labels_3d=None, gt_parts_3d=None, 
                    gt_embeddings=None, part_bboxes_3d=None, part_labels_3d=None, part_embeddings=None, gt_voxels=None):
        """
        Test function without augmentaiton.
        """
        img_feats = self.extract_feat(img=img, img_metas=img_metas)

        bbox_pts = self.simple_test_pts(
            img_feats, img_metas, rescale=rescale, gt_bboxes_3d=gt_bboxes_3d, gt_labels_3d=gt_labels_3d, gt_parts_3d=gt_parts_3d, 
            gt_embeddings=gt_embeddings, part_bboxes_3d=part_bboxes_3d, part_labels_3d=part_labels_3d, part_embeddings=part_embeddings, gt_voxels=gt_voxels)
        
        return bbox_pts

    def aug_test_pts(self, feats, img_metas, rescale=False):
        feats_list = []
        for j in range(len(feats[0])):
            feats_list_level = []
            for i in range(len(feats)):
                feats_list_level.append(feats[i][j])
            feats_list.append(torch.stack(feats_list_level, -1).mean(-1))
        outs = self.pts_bbox_head(feats_list, img_metas)
        bbox_list = self.pts_bbox_head.get_bboxes(
            outs, img_metas, rescale=rescale)
        bbox_results = [
            bbox3d2result(bboxes, scores, labels)
            for bboxes, scores, labels in bbox_list
        ]
        return bbox_results

    def aug_test(self, img_metas, imgs=None, rescale=False):
        """
        Test function with augmentaiton.
        """
        img_feats = self.extract_feats(img_metas, imgs)
        img_metas = img_metas[0]
        bbox_list = [dict() for i in range(len(img_metas))]
        bbox_pts = self.aug_test_pts(img_feats, img_metas, rescale)
        for result_dict, pts_bbox in zip(bbox_list, bbox_pts):
            result_dict['pts_bbox'] = pts_bbox
        return bbox_list
    