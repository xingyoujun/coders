import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import Conv2d, Linear, bias_init_with_prob
from mmcv.cnn.bricks.transformer import build_positional_encoding
from mmcv.runner import force_fp32
from mmdet.core import build_assigner, build_sampler, multi_apply, reduce_mean
from mmdet.models.utils import build_transformer
from mmdet.models import HEADS, build_loss
from mmdet.models.dense_heads.anchor_free_head import AnchorFreeHead
from mmdet.models.utils.transformer import inverse_sigmoid
from mmdet3d.core.bbox.coders import build_bbox_coder
from projects.mmdet3d_plugin.core.bbox.util import normalize_bbox
import numpy as np
import math
from mmdet.models.utils import NormedLinear
from projects.mmdet3d_plugin.core.bbox.util import cross_product

def pos2posemb3d(pos, num_pos_feats=128, temperature=10000):
    scale = 2 * math.pi
    pos = pos * scale
    dim_t = torch.arange(num_pos_feats, dtype=torch.float32, device=pos.device)
    dim_t = temperature ** (2 * (dim_t // 2) / num_pos_feats)
    pos_x = pos[..., 0, None] / dim_t
    pos_y = pos[..., 1, None] / dim_t
    pos_z = pos[..., 2, None] / dim_t
    pos_x = torch.stack((pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()), dim=-1).flatten(-2)
    pos_y = torch.stack((pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()), dim=-1).flatten(-2)
    pos_z = torch.stack((pos_z[..., 0::2].sin(), pos_z[..., 1::2].cos()), dim=-1).flatten(-2)
    posemb = torch.cat((pos_y, pos_x, pos_z), dim=-1)
    return posemb

@HEADS.register_module()
class CodersHead(AnchorFreeHead):
    """
    Implements the Coders transformer head.
    """
    _version = 2
    def __init__(self,
                 num_classes,
                 in_channels,
                 num_query=100,
                 embed_dims=256,
                 num_reg_fcs=2,
                 transformer=None,
                 sync_cls_avg_factor=False,
                 positional_encoding=dict(
                     type='SinePositionalEncoding',
                     num_feats=128,
                     normalize=True),
                 code_weights=None,
                 bbox_coder=None,
                 loss_cls=dict(
                     type='CrossEntropyLoss',
                     bg_cls_weight=0.1,
                     use_sigmoid=False,
                     loss_weight=1.0,
                     class_weight=1.0),
                 loss_bbox=dict(type='L1Loss', loss_weight=5.0),
                 loss_rot=dict(type='Rot3dLoss', loss_weight=1.0),
                 loss_embedding=dict(type='L1Loss', loss_weight=0.5),
                 loss_iou=dict(type='GIoULoss', loss_weight=2.0),
                 train_cfg=dict(
                     assigner=dict(
                         type='HungarianAssigner',
                         cls_cost=dict(type='ClassificationCost', weight=1.),
                         reg_cost=dict(type='BBoxL1Cost', weight=5.0),
                         iou_cost=dict(
                             type='IoUCost', iou_mode='giou', weight=2.0))),
                 test_cfg=dict(max_per_img=100),
                 with_position=True,
                 with_multiview=False,
                 depth_step=0.8,
                 depth_num=64,
                 LID=False,
                 depth_start = 10,
                 depth_end = 200,
                 position_range=[-65, -65, -8.0, 65, 65, 8.0],
                 init_cfg=None,
                 normedlinear=False,
                 with_part=False,
                 **kwargs):

        if 'code_size' in kwargs:
            self.code_size = kwargs['code_size']
        else:
            self.code_size = 12
        if code_weights is not None:
            self.code_weights = code_weights
        else:
            self.code_weights = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        self.code_weights = self.code_weights[:self.code_size]
        self.bg_cls_weight = 0
        self.sync_cls_avg_factor = sync_cls_avg_factor
        class_weight = loss_cls.get('class_weight', None)
        if class_weight is not None and (self.__class__ is S3DHead):
            assert isinstance(class_weight, float), 'Expected ' \
                'class_weight to have type float. Found ' \
                f'{type(class_weight)}.'
            # NOTE following the official DETR rep0, bg_cls_weight means
            # relative classification weight of the no-object class.
            bg_cls_weight = loss_cls.get('bg_cls_weight', class_weight)
            assert isinstance(bg_cls_weight, float), 'Expected ' \
                'bg_cls_weight to have type float. Found ' \
                f'{type(bg_cls_weight)}.'
            class_weight = torch.ones(num_classes + 1) * class_weight
            # set background class as the last indice
            class_weight[num_classes] = bg_cls_weight
            loss_cls.update({'class_weight': class_weight})
            if 'bg_cls_weight' in loss_cls:
                loss_cls.pop('bg_cls_weight')
            self.bg_cls_weight = bg_cls_weight

        if train_cfg:
            assert 'assigner' in train_cfg, 'assigner should be provided '\
                'when train_cfg is set.'
            assigner = train_cfg['assigner']
            assert loss_cls['loss_weight'] == assigner['cls_cost']['weight'], \
                'The classification weight for loss and matcher should be' \
                'exactly the same.'
            assert loss_bbox['loss_weight'] == assigner['reg_cost'][
                'weight'], 'The regression L1 weight for loss and matcher ' \
                'should be exactly the same.'
            self.assigner = build_assigner(assigner)
            sampler_cfg = dict(type='PseudoSampler')
            self.sampler = build_sampler(sampler_cfg, context=self)

        self.num_query = num_query
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.num_reg_fcs = num_reg_fcs
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.fp16_enabled = False
        self.embed_dims = embed_dims
        self.depth_step = depth_step
        self.depth_num = depth_num
        self.position_dim = 3 * self.depth_num
        self.position_range = position_range
        self.LID = LID
        self.depth_start = depth_start
        self.depth_end = depth_end
        self.position_level = 0
        self.with_position = with_position
        self.with_multiview = with_multiview
        self.with_part = with_part
        self.with_embedding = True
        self.part_query_num = 6
        assert 'num_feats' in positional_encoding
        num_feats = positional_encoding['num_feats']
        assert num_feats * 2 == self.embed_dims, 'embed_dims should' \
            f' be exactly 2 times of num_feats. Found {self.embed_dims}' \
            f' and {num_feats}.'
        self.act_cfg = transformer.get('act_cfg',
                                       dict(type='ReLU', inplace=True))
        self.normedlinear = normedlinear
        self.num_pred = transformer['decoder']['num_layers']
        super(CodersHead, self).__init__(num_classes, in_channels, init_cfg = init_cfg)

        self.loss_cls = build_loss(loss_cls)
        self.loss_bbox = build_loss(loss_bbox)
        self.loss_rot = build_loss(loss_rot)
        self.loss_embedding = build_loss(loss_embedding)
        self.loss_iou = build_loss(loss_iou)

        if self.loss_cls.use_sigmoid:
            self.cls_out_channels = num_classes
        else:
            self.cls_out_channels = num_classes + 1

        self.positional_encoding = build_positional_encoding(
                positional_encoding)
        self.transformer = build_transformer(transformer)

        self.code_weights = nn.Parameter(torch.tensor(
            self.code_weights, requires_grad=False), requires_grad=False)
        self.bbox_coder = build_bbox_coder(bbox_coder)
        self.pc_range = self.bbox_coder.pc_range
        self._init_layers()

    def _init_layers(self):
        """
        Initialize layers of the transformer head.
        """
        if self.with_position:
            self.input_proj = Conv2d(
                self.in_channels, self.embed_dims, kernel_size=1)
        else:
            self.input_proj = Conv2d(
                self.in_channels, self.embed_dims, kernel_size=1)

        cls_branch = []
        for _ in range(self.num_reg_fcs):
            cls_branch.append(Linear(self.embed_dims, self.embed_dims))
            cls_branch.append(nn.LayerNorm(self.embed_dims))
            cls_branch.append(nn.ReLU(inplace=True))
        if self.normedlinear:
            cls_branch.append(NormedLinear(self.embed_dims, self.cls_out_channels))
        else:
            cls_branch.append(Linear(self.embed_dims, self.cls_out_channels))
        fc_cls = nn.Sequential(*cls_branch)

        reg_branch = []
        for _ in range(self.num_reg_fcs):
            reg_branch.append(Linear(self.embed_dims, self.embed_dims))
            reg_branch.append(nn.ReLU())
        reg_branch.append(Linear(self.embed_dims, 12))
        reg_branch = nn.Sequential(*reg_branch)

        part_reg_branch = []
        for _ in range(self.num_reg_fcs):
            part_reg_branch.append(Linear(self.embed_dims, self.embed_dims))
            part_reg_branch.append(nn.ReLU())
        part_reg_branch.append(Linear(self.embed_dims, 6))
        part_reg_branch = nn.Sequential(*part_reg_branch)


        self.cls_branches = nn.ModuleList(
            [fc_cls for _ in range(self.num_pred)])
        self.reg_branches = nn.ModuleList(
            [reg_branch for _ in range(self.num_pred)])
        self.part_reg_branches = nn.ModuleList(
            [part_reg_branch for _ in range(self.num_pred)])
        
        if self.with_embedding:
            embedding_branch = []
            for _ in range(self.num_reg_fcs):
                embedding_branch.append(Linear(self.embed_dims, self.embed_dims))
                embedding_branch.append(nn.ReLU())
            embedding_branch.append(Linear(self.embed_dims, 64))
            embedding_branch = nn.Sequential(*embedding_branch)

            self.embedding_branches = nn.ModuleList(
            [embedding_branch for _ in range(self.num_pred)])

            part_embedding_branch = []
            for _ in range(self.num_reg_fcs):
                part_embedding_branch.append(Linear(self.embed_dims, self.embed_dims))
                part_embedding_branch.append(nn.ReLU())
            part_embedding_branch.append(Linear(self.embed_dims, 64))
            part_embedding_branch = nn.Sequential(*part_embedding_branch)

            self.part_embedding_branches = nn.ModuleList(
            [part_embedding_branch for _ in range(self.num_pred)])
            
        if self.with_part:
            part_branch = []
            for _ in range(self.num_reg_fcs):
                part_branch.append(Linear(self.embed_dims, self.embed_dims))
                part_branch.append(nn.LayerNorm(self.embed_dims))
                part_branch.append(nn.ReLU(inplace=True))
            if self.normedlinear:
                part_branch.append(NormedLinear(self.embed_dims, 2))
            else:
                part_branch.append(Linear(self.embed_dims, 2))
            part_branch = nn.Sequential(*part_branch)
            
            self.part_branches = nn.ModuleList(
            [part_branch for _ in range(self.num_pred)])

        if self.with_multiview:
            self.adapt_pos3d = nn.Sequential(
                nn.Conv2d(self.embed_dims*3//2, self.embed_dims*4, kernel_size=1, stride=1, padding=0),
                nn.ReLU(),
                nn.Conv2d(self.embed_dims*4, self.embed_dims, kernel_size=1, stride=1, padding=0),
            )
        else:
            self.adapt_pos3d = nn.Sequential(
                nn.Conv2d(self.embed_dims, self.embed_dims, kernel_size=1, stride=1, padding=0),
                nn.ReLU(),
                nn.Conv2d(self.embed_dims, self.embed_dims, kernel_size=1, stride=1, padding=0),
            )

        if self.with_position:
            self.position_encoder = nn.Sequential(
                nn.Conv2d(self.position_dim, self.embed_dims*4, kernel_size=1, stride=1, padding=0),
                nn.ReLU(),
                nn.Conv2d(self.embed_dims*4, self.embed_dims, kernel_size=1, stride=1, padding=0),
            )

        self.reference_points = nn.Embedding(self.num_query, 3)
        self.query_embedding = nn.Sequential(
            nn.Linear(self.embed_dims*3//2, self.embed_dims),
            nn.ReLU(),
            nn.Linear(self.embed_dims, self.embed_dims),
        )

    def init_weights(self):
        """
        Initialize weights of the transformer head.
        """
        # The initialization for transformer is important
        self.transformer.init_weights()
        nn.init.uniform_(self.reference_points.weight.data, 0, 1)
        # TODO
        if self.loss_cls.use_sigmoid:
            bias_init = bias_init_with_prob(0.01)
            for m in self.cls_branches:
                nn.init.constant_(m[-1].bias, bias_init)
            if self.with_part:
                for m in self.part_branches:
                    nn.init.constant_(m[-1].bias, bias_init)
                # for m in self.part_cls_branches:
                #     nn.init.constant_(m[-1].bias, bias_init)

    def position_embeding(self, img_feats, img_metas, masks=None):
        eps = 1e-5
        pad_h, pad_w, _ = img_metas[0]['pad_shape'][0]
        bf = [img_meta['intrinsics'][0][0][0] * img_meta['interocular_distance'] for img_meta in img_metas]
        B, N, C, H, W = img_feats[self.position_level].shape
        coords_h = torch.arange(H, device=img_feats[0].device).float() * pad_h / H
        coords_w = torch.arange(W, device=img_feats[0].device).float() * pad_w / W

        index  = torch.arange(start=0, end=self.depth_num, step=1, device=img_feats[0].device).float()
        bin_size = (0.2 * pad_w) / self.depth_num
        coords_delta = (0.07 * pad_w + bin_size * index)
        coords_d = coords_delta

        D = coords_d.shape[0]
        coords = torch.stack(torch.meshgrid([coords_w, coords_h, coords_d])).permute(1, 2, 3, 0) # W, H, D, 3
        coords = torch.cat((coords, torch.ones_like(coords[..., :1])), -1)

        coords = coords.view(1, W, H, D, 4).repeat(B, 1, 1, 1, 1)
        bf = np.asarray(bf)
        bf = coords.new_tensor(bf)
        bf = bf.view(B, 1, 1, 1, 1).repeat(1, W, H, D, 1)
        coords[...,2:3] = bf / coords[...,2:3]
        coords[..., :2] = coords[..., :2] * torch.maximum(coords[..., 2:3], torch.ones_like(coords[..., 2:3])*eps)

        intrinsics = []
        for img_meta in img_metas:
            cam_k = []
            for i in range(len(img_meta['intrinsics'])):
                cam_k.append(np.linalg.inv(img_meta['intrinsics'][i]))
            intrinsics.append(np.asarray(cam_k))
        intrinsics = np.asarray(intrinsics)
        intrinsics = coords.new_tensor(intrinsics) # (B, N, 4, 4)
        
        coords = coords.view(B, 1, W, H, D, 4, 1).repeat(1, N, 1, 1, 1, 1, 1)
        intrinsics = intrinsics.view(B, N, 1, 1, 1, 4, 4).repeat(1, 1, W, H, D, 1, 1)
        coords3d = torch.matmul(intrinsics, coords).squeeze(-1)
        for i, img_meta in enumerate(img_metas):
            coords3d[i,1,:,:,:,0] += img_meta['interocular_distance']

        intrinsics = []
        for img_meta in img_metas:
            cam_k = []
            for i in range(len(img_meta['intrinsics'])):
                cam_k.append(img_meta['intrinsics'][0])
            intrinsics.append(np.asarray(cam_k))
        intrinsics = np.asarray(intrinsics)
        intrinsics = coords.new_tensor(intrinsics) # (B, N, 4, 4)            
        intrinsics = intrinsics.view(B, N, 1, 1, 1, 4, 4).repeat(1, 1, W, H, D, 1, 1)
        coordsuvd = torch.matmul(intrinsics, coords3d.unsqueeze(-1)).squeeze(-1)[..., :3]
        coordsuvd[..., :2] = coordsuvd[..., :2] / torch.maximum(coordsuvd[..., 2:3], torch.ones_like(coordsuvd[..., 2:3])*eps)

        coords3d = coordsuvd
        coords3d[...,2] = coords_delta

        coords3d[..., 0:1] = (coords3d[..., 0:1] - self.position_range[0]) / (self.position_range[3] - self.position_range[0])
        coords3d[..., 1:2] = (coords3d[..., 1:2] - self.position_range[1]) / (self.position_range[4] - self.position_range[1])
        coords3d[..., 2:3] = (coords3d[..., 2:3] - self.position_range[2]) / (self.position_range[5] - self.position_range[2])

        coords_mask = (coords3d > 1.0) | (coords3d < 0.0) 
        coords_mask = coords_mask.flatten(-2).sum(-1) > (D * 0.5)
        coords_mask = masks | coords_mask.permute(0, 1, 3, 2)
        coords3d = coords3d.permute(0, 1, 4, 5, 3, 2).contiguous().view(B*N, -1, H, W)
        coords3d = inverse_sigmoid(coords3d)
        coords_position_embeding = self.position_encoder(coords3d)
        
        return coords_position_embeding.view(B, N, self.embed_dims, H, W), coords_mask

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        """
        load checkpoints.
        """
        # Names of some parameters in has been changed.
        version = local_metadata.get('version', None)
        if (version is None or version < 2) and self.__class__ is S3DHead:
            convert_dict = {
                '.self_attn.': '.attentions.0.',
                # '.ffn.': '.ffns.0.',
                '.multihead_attn.': '.attentions.1.',
                '.decoder.norm.': '.decoder.post_norm.'
            }
            state_dict_keys = list(state_dict.keys())
            for k in state_dict_keys:
                for ori_key, convert_key in convert_dict.items():
                    if ori_key in k:
                        convert_key = k.replace(ori_key, convert_key)
                        state_dict[convert_key] = state_dict[k]
                        del state_dict[k]

        super(AnchorFreeHead,
              self)._load_from_state_dict(state_dict, prefix, local_metadata,
                                          strict, missing_keys,
                                          unexpected_keys, error_msgs)
    
    def forward(self, mlvl_feats, img_metas, is_training=True, gt_bboxes_list=None, gt_labels_list=None, gt_bboxes_ignore_list=None, gt_parts_list=None):
        """
        Forward function.
        """
        x = mlvl_feats[0]
        batch_size, num_cams = x.size(0), x.size(1)
        input_img_h, input_img_w, _ = img_metas[0]['pad_shape'][0]
        masks = x.new_ones(
            (batch_size, num_cams, input_img_h, input_img_w))

        for img_id in range(batch_size):
            for cam_id in range(num_cams):
                img_h, img_w, _ = img_metas[img_id]['img_shape'][cam_id]
                masks[img_id, cam_id, :img_h, :img_w] = 0
        x = self.input_proj(x.flatten(0,1))
        x = x.view(batch_size, num_cams, *x.shape[-3:])
        # interpolate masks to have the same spatial shape with x
        masks = F.interpolate(
            masks, size=x.shape[-2:]).to(torch.bool)

        if self.with_position:
            coords_position_embeding, _ = self.position_embeding(mlvl_feats, img_metas, masks)
            pos_embed = coords_position_embeding
            if self.with_multiview:
                sin_embed = self.positional_encoding(masks)
                sin_embed = self.adapt_pos3d(sin_embed.flatten(0, 1)).view(x.size())
                pos_embed = pos_embed + sin_embed
            else:
                pos_embeds = []
                for i in range(num_cams):
                    xy_embed = self.positional_encoding(masks[:, i, :, :])
                    pos_embeds.append(xy_embed.unsqueeze(1))
                sin_embed = torch.cat(pos_embeds, 1)
                sin_embed = self.adapt_pos3d(sin_embed.flatten(0, 1)).view(x.size())
                pos_embed = pos_embed + sin_embed
        else:
            if self.with_multiview:
                pos_embed = self.positional_encoding(masks)
                pos_embed = self.adapt_pos3d(pos_embed.flatten(0, 1)).view(x.size())
            else:
                pos_embeds = []
                for i in range(num_cams):
                    pos_embed = self.positional_encoding(masks[:, i, :, :])
                    pos_embeds.append(pos_embed.unsqueeze(1))
                pos_embed = torch.cat(pos_embeds, 1)

        reference_points = self.reference_points.weight
        query_embeds = self.query_embedding(pos2posemb3d(reference_points))
        reference_points = reference_points.unsqueeze(0).repeat(batch_size, 1, 1) #.sigmoid()

        # TODO for now reg_branches isn't used, need to check if usefull
        outs_dec, _ = self.transformer(x, masks, query_embeds, pos_embed, self.reg_branches)
        outs_dec = torch.nan_to_num(outs_dec)
        outputs_classes = []
        outputs_coords = []
        outputs_parts = []
        outputs_parts_reg = []
        outputs_embeddings = []
        outputs_part_embeddings = []
        for lvl in range(outs_dec.shape[0]):
            reference = inverse_sigmoid(reference_points.clone())
            assert reference.shape[-1] == 3
            outputs_class = self.cls_branches[lvl](outs_dec[lvl])
            tmp = self.reg_branches[lvl](outs_dec[lvl])
            part_tmp = self.part_reg_branches[lvl](outs_dec[lvl])
            outputs_part = self.part_branches[lvl](outs_dec[lvl])
            outputs_embedding = self.embedding_branches[lvl](outs_dec[lvl])
            outputs_part_embedding = self.part_embedding_branches[lvl](outs_dec[lvl])
                
            tmp[..., 0:3] += reference[..., 0:3]
            tmp[..., 0:3] = tmp[..., 0:3].sigmoid()

            outputs_coord = tmp
            outputs_classes.append(outputs_class)
            outputs_coords.append(outputs_coord)
            outputs_parts_reg.append(part_tmp)
            outputs_parts.append(outputs_part)
            outputs_embeddings.append(outputs_embedding)
            outputs_part_embeddings.append(outputs_part_embedding)

        all_cls_scores = torch.stack(outputs_classes)
        all_bbox_preds = torch.stack(outputs_coords)
        all_part_scores = torch.stack(outputs_parts)
        all_parts_preds = torch.stack(outputs_parts_reg)
        all_embedding_preds = torch.stack(outputs_embeddings)
        all_part_embedding_preds = torch.stack(outputs_part_embeddings)

        all_bbox_preds[..., 0:1] = (all_bbox_preds[..., 0:1] * (self.pc_range[3] - self.pc_range[0]) + self.pc_range[0])
        all_bbox_preds[..., 1:2] = (all_bbox_preds[..., 1:2] * (self.pc_range[4] - self.pc_range[1]) + self.pc_range[1])
        all_bbox_preds[..., 2:3] = (all_bbox_preds[..., 2:3] * (self.pc_range[5] - self.pc_range[2]) + self.pc_range[2])

        x_raw = all_bbox_preds[..., 6:9] 
        y_raw = all_bbox_preds[..., 9:12] 

        x_n = F.normalize(x_raw, p=2, dim=-1)
        z_n = cross_product(x_n, y_raw) 
        z_n = F.normalize(z_n, p=2, dim=-1)
        y_n = cross_product(z_n, x_n) 

        matrix = torch.cat((x_n, y_n, z_n), -1) 

        final_bbox_preds = torch.cat((all_bbox_preds[...,:6], matrix), dim=-1)
        all_bbox_preds = final_bbox_preds

        outs = {
            'all_cls_scores': all_cls_scores,
            'all_bbox_preds': all_bbox_preds,
            'all_part_scores': all_part_scores,
            'all_embedding_preds': all_embedding_preds,
            'all_parts_preds': all_parts_preds,
            'all_part_embedding_preds':all_part_embedding_preds,
            'enc_cls_scores': None,
            'enc_bbox_preds': None,
        }
                
        return outs

    def _get_target_single(self,
                           cls_score,
                           bbox_pred,
                           gt_labels,
                           gt_bboxes,
                           gt_bboxes_ignore=None,
                           gt_parts=None,
                           gt_embeddings=None):
        """"
        Compute regression and classification targets for one image.
        Outputs from a single decoder layer of a single feature level are used.
        """
        num_bboxes = bbox_pred.size(0)
        # assigner and sampler
        assign_result = self.assigner.assign(bbox_pred, cls_score, gt_bboxes,
                                             gt_labels, gt_bboxes_ignore)
        sampling_result = self.sampler.sample(assign_result, bbox_pred,
                                              gt_bboxes)
        pos_inds = sampling_result.pos_inds
        neg_inds = sampling_result.neg_inds
        gt_pos_inds = sampling_result.pos_assigned_gt_inds

        labels = gt_bboxes.new_full((num_bboxes, ), cls_score.shape[-1], dtype=torch.long)
        labels[pos_inds] = gt_labels[sampling_result.pos_assigned_gt_inds]
        label_weights = gt_bboxes.new_ones(num_bboxes)

        if gt_parts is not None:
            parts = gt_bboxes.new_full((num_bboxes, ), 2, dtype=torch.long)
            parts[pos_inds] = gt_parts[sampling_result.pos_assigned_gt_inds]
            parts_weights = gt_bboxes.new_zeros(num_bboxes)
            parts_weights[pos_inds] = 1.0
        else:
            parts = None
            parts_weights = None
        
        if gt_embeddings is not None:
            embeddings = gt_embeddings.new_zeros(bbox_pred.shape[0],gt_embeddings.shape[-1])
            embeddings[pos_inds] = gt_embeddings[sampling_result.pos_assigned_gt_inds]
            embeddings_weights = gt_embeddings.new_zeros(bbox_pred.shape[0],gt_embeddings.shape[-1])
            embeddings_weights[pos_inds] = 1.0
        else:
            embeddings = None
            embeddings_weights = None

        code_size = gt_bboxes.size(1)
        bbox_targets = bbox_pred.new_zeros(bbox_pred.shape[0], code_size)
        bbox_weights = bbox_pred.new_zeros(bbox_pred.shape[0], code_size)
        bbox_weights[pos_inds] = 1.0
        if len(sampling_result.pos_gt_bboxes) == 0:
            sampling_result.pos_gt_bboxes = sampling_result.pos_gt_bboxes.view(-1, bbox_targets.shape[-1])
        bbox_targets[pos_inds] = sampling_result.pos_gt_bboxes

        return (labels, label_weights, bbox_targets, bbox_weights, parts, parts_weights, embeddings, embeddings_weights,
                pos_inds, neg_inds, gt_pos_inds)

    def get_targets(self,
                    cls_scores_list,
                    bbox_preds_list,
                    gt_bboxes_list,
                    gt_labels_list,
                    gt_bboxes_ignore_list=None,
                    gt_parts_list=None,
                    gt_embeddings_list=None):
        """
        Compute regression and classification targets for a batch image.
        Outputs from a single decoder layer of a single feature level are used.
        """
        assert gt_bboxes_ignore_list is None, \
            'Only supports for gt_bboxes_ignore setting to None.'
        num_imgs = len(cls_scores_list)
        gt_bboxes_ignore_list = [
            gt_bboxes_ignore_list for _ in range(num_imgs)
        ]
        if gt_embeddings_list is None:
            gt_embeddings_list = [
                gt_embeddings_list for _ in range(num_imgs)
            ]

        tmp = multi_apply(
             self._get_target_single, cls_scores_list, bbox_preds_list,
             gt_labels_list, gt_bboxes_list, gt_bboxes_ignore_list, gt_parts_list, gt_embeddings_list)
        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list, parts_list, parts_weights_list, 
         embeddings_list, embeddings_weights_list, pos_inds_list, neg_inds_list, gt_pos_inds_list) = tmp

        num_total_pos = sum((inds.numel() for inds in pos_inds_list))
        num_total_neg = sum((inds.numel() for inds in neg_inds_list))
        return (labels_list, label_weights_list, bbox_targets_list,
                bbox_weights_list, parts_list, parts_weights_list, embeddings_list, embeddings_weights_list,
                num_total_pos, num_total_neg, pos_inds_list, neg_inds_list, gt_pos_inds_list)

    def loss_single(self,
                    cls_scores,
                    bbox_preds,
                    parts_scores,
                    parts_preds,
                    embedding_preds,
                    part_embedding_preds,
                    gt_bboxes_list,
                    gt_labels_list,
                    gt_parts_list,
                    gt_embeddings_list,
                    gt_bboxes_ignore_list=None,
                    with_part=True):
        """
        Loss function for outputs from a single decoder layer of a single
        feature level.
        """
        if cls_scores.shape[1] == 0:
            assert self.sync_cls_avg_factor==False
            num_total_pos = cls_scores.new_tensor([1])
            num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()
            return cls_scores.sum(), bbox_preds.sum(), None, embedding_preds.sum()

        num_imgs = cls_scores.size(0)
        cls_scores_list = [cls_scores[i] for i in range(num_imgs)]
        bbox_preds_list = [bbox_preds[i] for i in range(num_imgs)]
        
        cls_reg_targets = self.get_targets(cls_scores_list, bbox_preds_list,
                                           gt_bboxes_list, gt_labels_list, 
                                           gt_bboxes_ignore_list, gt_parts_list, gt_embeddings_list)

        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list, parts_list, parts_weights_list,
         embeddings_list, embeddings_weights_list, num_total_pos, num_total_neg, _, _, _) = cls_reg_targets
        gt_pos_inds_list = cls_reg_targets[-1]
        labels = torch.cat(labels_list, 0)
        label_weights = torch.cat(label_weights_list, 0)
        bbox_targets = torch.cat(bbox_targets_list, 0)
        bbox_weights = torch.cat(bbox_weights_list, 0)
        embeddings = torch.cat(embeddings_list, 0)
        embeddings_weights = torch.cat(embeddings_weights_list, 0)

        if with_part:
            parts = torch.cat(parts_list, 0)
            parts_weights = torch.cat(parts_weights_list, 0)

        # classification loss
        cls_scores = cls_scores.reshape(-1, cls_scores.shape[-1])
        # construct weighted avg_factor to match with the official DETR repo
        cls_avg_factor = num_total_pos * 1.0 + \
            num_total_neg * self.bg_cls_weight
        if self.sync_cls_avg_factor:
            cls_avg_factor = reduce_mean(
                cls_scores.new_tensor([cls_avg_factor]))

        cls_avg_factor = max(cls_avg_factor, 1)
        loss_cls = self.loss_cls(cls_scores, labels, label_weights, avg_factor=cls_avg_factor)

        # Compute the average number of gt boxes accross all gpus, for
        # normalization purposes
        num_total_pos = loss_cls.new_tensor([num_total_pos])
        num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()
        
        with_parts = parts == 1
        num_total_pos_part = with_parts.sum()
        num_total_pos_part = loss_cls.new_tensor([num_total_pos_part])
        num_total_pos_part = torch.clamp(reduce_mean(num_total_pos_part), min=1).item()
        
        if with_part:
            parts_scores = parts_scores.reshape(-1, parts_scores.shape[-1])
            loss_parts = self.loss_cls(parts_scores, parts, parts_weights, avg_factor=num_total_pos)
        else:
            loss_parts = None

        # regression L1 loss
        bbox_preds = bbox_preds.reshape(-1, bbox_preds.size(-1))
        parts_preds = parts_preds.reshape(-1, parts_preds.size(-1))
        normalized_bbox_targets = normalize_bbox(bbox_targets, self.pc_range)
        isnotnan = torch.isfinite(normalized_bbox_targets).all(dim=-1)
        bbox_weights = bbox_weights[:, :6] * self.code_weights[:6]

        loss_bbox = self.loss_bbox(bbox_preds[isnotnan, :6], normalized_bbox_targets[isnotnan, :6], bbox_weights[isnotnan, :6], avg_factor=num_total_pos)
        loss_part = self.loss_bbox(parts_preds[with_parts, :6], normalized_bbox_targets[with_parts, 6:12], bbox_weights[with_parts, :6], avg_factor=num_total_pos_part)
        assert normalized_bbox_targets.shape[-1] == 21
        loss_rot = self.loss_rot(bbox_preds[isnotnan, 6:], normalized_bbox_targets[isnotnan, 12:], avg_factor=num_total_pos)
        loss_rot = torch.nan_to_num(loss_rot)
        loss_part = torch.nan_to_num(loss_part)
        loss_bbox = loss_bbox + loss_rot + loss_part

        # regression L1 loss
        embedding_preds = embedding_preds.reshape(-1, embedding_preds.size(-1))
        part_embedding_preds = part_embedding_preds.reshape(-1, part_embedding_preds.size(-1))
        loss_embedding = self.loss_embedding(embedding_preds[isnotnan], embeddings[isnotnan, :64], embeddings_weights[isnotnan, :64], avg_factor=num_total_pos)
        loss_part_embedding = self.loss_embedding(part_embedding_preds[with_parts], embeddings[with_parts, 64:], embeddings_weights[with_parts, 64:], avg_factor=num_total_pos_part)
        loss_part_embedding = torch.nan_to_num(loss_part_embedding)
        loss_embedding = loss_embedding + loss_part_embedding
        
        loss_cls = torch.nan_to_num(loss_cls)
        loss_bbox = torch.nan_to_num(loss_bbox)
        loss_embedding = torch.nan_to_num(loss_embedding)
        if with_part:
            loss_parts = torch.nan_to_num(loss_parts)

        return loss_cls, loss_bbox, loss_parts, loss_embedding
    
    @force_fp32(apply_to=('preds_dicts'))
    def loss(self,
             gt_bboxes_list,
             gt_labels_list,
             gt_parts_list,
             gt_embeddings_list,
             part_bboxes_list,
             part_labels_list,
             part_embeddings_list,
             preds_dicts,
             img_metas,
             gt_bboxes_ignore=None):
        """
        Loss function.
        """
        assert gt_bboxes_ignore is None, \
            f'{self.__class__.__name__} only supports ' \
            f'for gt_bboxes_ignore setting to None.'

        all_cls_scores = preds_dicts['all_cls_scores']
        all_bbox_preds = preds_dicts['all_bbox_preds']
        enc_cls_scores = preds_dicts['enc_cls_scores']
        enc_bbox_preds = preds_dicts['enc_bbox_preds']

        all_part_scores = preds_dicts['all_part_scores']
        all_parts_preds = preds_dicts['all_parts_preds']
        all_embedding_preds = preds_dicts['all_embedding_preds']
        all_part_embedding_preds = preds_dicts['all_part_embedding_preds']
        
        num_dec_layers = len(all_cls_scores)
        device = gt_labels_list[0].device
        gt_bboxes_list = [torch.cat(
            (gt_bboxes.gravity_center, gt_bboxes.tensor[:, 3:]),
            dim=1).to(device) for gt_bboxes in gt_bboxes_list]
        
        for i in range(len(img_metas)):
            if len(gt_bboxes_list[0]) != 0:
                bf = img_metas[i]['intrinsics'][0][0][0] * img_metas[i]['interocular_distance']
                intrinsics = img_metas[i]['intrinsics'][0]
                intrinsics = np.asarray(intrinsics)
                intrinsics = all_cls_scores.new_tensor(intrinsics) # (B, N, 4, 4)
                xyz = gt_bboxes_list[i][:,:3]
                part_xyz = gt_bboxes_list[i][:,:3] + gt_bboxes_list[i][:,15:18]
                xyz = torch.cat((xyz,xyz.new_ones((xyz.shape[0],1))), dim=-1)
                part_xyz = torch.cat((part_xyz,part_xyz.new_ones((part_xyz.shape[0],1))), dim=-1)
                uvd = torch.matmul(intrinsics, xyz.T).T
                uvd[:,:2] = uvd[:,:2] / uvd[:,2:3]
                uvd[...,2] = bf / uvd[...,2]
                part_uvd = torch.matmul(intrinsics, part_xyz.T).T
                part_uvd[:,:2] = part_uvd[:,:2] / part_uvd[:,2:3]
                part_uvd[...,2] = bf / part_uvd[...,2]
                part_uvd[...,:2] = part_uvd[...,:2] - uvd[..., :2]
                gt_bboxes_list[i][:,:3] = uvd[:, :3]
                gt_bboxes_list[i][:,15:18] = part_uvd[:, :3]

        all_gt_bboxes_list = [gt_bboxes_list for _ in range(num_dec_layers)]
        all_gt_labels_list = [gt_labels_list for _ in range(num_dec_layers)]
        all_gt_parts_list = [gt_parts_list for _ in range(num_dec_layers)]
        all_gt_embeddings_list = [gt_embeddings_list for _ in range(num_dec_layers)]
        
        all_gt_bboxes_ignore_list = [
            gt_bboxes_ignore for _ in range(num_dec_layers)
        ]
        
        losses_cls, losses_bbox, losses_parts, losses_embeddings = multi_apply(
            self.loss_single, all_cls_scores, all_bbox_preds, all_part_scores, all_parts_preds, all_embedding_preds, all_part_embedding_preds,
            all_gt_bboxes_list, all_gt_labels_list, all_gt_parts_list, all_gt_embeddings_list,
            all_gt_bboxes_ignore_list)

        loss_dict = dict()
        # loss of proposal generated from encode feature map.
        if enc_cls_scores is not None:
            binary_labels_list = [
                torch.zeros_like(gt_labels_list[i])
                for i in range(len(all_gt_labels_list))
            ]
            enc_loss_cls, enc_losses_bbox = \
                self.loss_single(enc_cls_scores, enc_bbox_preds,
                                 gt_bboxes_list, binary_labels_list, gt_bboxes_ignore)
            loss_dict['enc_loss_cls'] = enc_loss_cls
            loss_dict['enc_loss_bbox'] = enc_losses_bbox

        # loss from the last decoder layer
        loss_dict['loss_cls'] = losses_cls[-1]
        loss_dict['loss_bbox'] = losses_bbox[-1]
        loss_dict['loss_parts'] = losses_parts[-1]
        loss_dict['losses_embeddings'] = losses_embeddings[-1]
        
        num_dec_layer = 0
        for loss_cls_i, loss_bbox_i, loss_part_i, loss_embedding_i in zip(losses_cls[:-1],
                                           losses_bbox[:-1],
                                           losses_parts[:-1],
                                           losses_embeddings[:-1]):
            loss_dict[f'd{num_dec_layer}.loss_cls'] = loss_cls_i
            loss_dict[f'd{num_dec_layer}.loss_bbox'] = loss_bbox_i
            loss_dict[f'd{num_dec_layer}.loss_part'] = loss_part_i
            loss_dict[f'd{num_dec_layer}.loss_embedding'] = loss_embedding_i
            num_dec_layer += 1
        
        return loss_dict

    @force_fp32(apply_to=('preds_dicts'))
    def get_bboxes(self, preds_dicts, img_metas, rescale=False, for_part=False):
        """
        Generate bboxes from bbox head predictions.
        """
        preds_dicts = self.bbox_coder.decode(preds_dicts)
        num_samples = len(preds_dicts)

        ret_list = []
        for i in range(num_samples):
            preds = preds_dicts[i]
            bboxes = preds['bboxes']
            bboxes[:, 2] = bboxes[:, 2] - bboxes[:, 5] * 0.5
            bboxes = img_metas[i]['box_type_3d'](bboxes, bboxes.size(-1))
            scores = preds['scores']
            labels = preds['labels']
            masks = preds['masks']
            ret_list.append([bboxes, scores, labels, masks])
        return ret_list