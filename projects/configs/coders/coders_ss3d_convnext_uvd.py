_base_ = [
    '../default_runtime.py'
]
backbone_norm_cfg = dict(type='LN', requires_grad=True)
plugin=True
plugin_dir='projects/mmdet3d_plugin/'

checkpoint_file = 'https://download.openmmlab.com/mmclassification/v0/convnext/convnext-base_3rdparty_in21k_20220124-13b83eec.pth'  # noqa

# If point cloud range is changed, the models should also change their point
# cloud range accordingly
point_cloud_range = [0, 0, 64, 960, 600, 256]
voxel_size = [0.2, 0.2, 8]
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

class_names = ["banana", "book", "bottle", "bowl", "carrot", "corn", "cucumber", "cup", "dish", "fork", "knife", "lbox", "orange", "sbox", "scissor", "spoon"]

input_modality = dict(
    use_lidar=False,
    use_camera=True,
    use_radar=False,
    use_map=False,
    use_external=False)

train_pkl_ = 'ss3d_infos_train.pkl'
val_pkl_ = 'ss3d_infos_val.pkl'
test_pkl_ = 'ss3d_infos_val.pkl'

model = dict(
    type='Coders',
    use_grid_mask=True,
    img_backbone=dict(
        type='ConvNeXt',
        arch='base',
        out_indices=[2, 3],
        drop_path_rate=0.4,
        layer_scale_init_value=1.0,
        gap_before_final_norm=False,
        with_cp=True,
        init_cfg=dict(
            type='Pretrained', checkpoint=checkpoint_file,
            prefix='backbone.')),
    img_neck=dict(
        type='CPFPN',  ###remove unused parameters 
        in_channels=[512, 1024],
        out_channels=256,
        num_outs=2),
    pts_bbox_head=dict(
        type='CodersHead',
        num_classes=16,
        in_channels=256,
        num_query=300,
        LID=True,
        with_position=True,
        with_multiview=True,
        position_range=[0, 0, 64, 960, 600, 256],
        normedlinear=False,
        with_part=True,
        part_query_num=12,
        part_layer=6,
        depth_num=100,
        depth_start=30,
        depth_end=150,
        code_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        transformer=dict(
            type='PETRTransformer',
            decoder=dict(
                type='PETRTransformerDecoder',
                return_intermediate=True,
                num_layers=6,
                transformerlayers=dict(
                    type='PETRTransformerDecoderLayer',
                    attn_cfgs=[
                        dict(
                            type='MultiheadAttention',
                            embed_dims=256,
                            num_heads=8,
                            dropout=0.1),
                        dict(
                            type='PETRMultiheadAttention',
                            embed_dims=256,
                            num_heads=8,
                            dropout=0.1),
                        ],
                    feedforward_channels=2048,
                    ffn_dropout=0.1,
                    with_cp=True,
                    operation_order=('self_attn', 'norm', 'cross_attn', 'norm',
                                     'ffn', 'norm')),
            )),
        bbox_coder=dict(
            type='NMSFreeCoder',
            post_center_range=[0, 0, 64, 960, 600, 256],
            pc_range=point_cloud_range,
            max_num=10,
            voxel_size=voxel_size,
            score_threshold=0.3,
            num_classes=16), 
        positional_encoding=dict(
            type='SinePositionalEncoding3D', num_feats=128, normalize=True),
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=2.0),
        loss_bbox=dict(type='L1Loss', loss_weight=0.06),
        loss_rot=dict(type='Rot3dLoss', loss_weight=5.0),
        loss_embedding=dict(type='L1Loss', loss_weight=0.2),
        loss_iou=dict(type='GIoULoss', loss_weight=0.0)),
    # model training and testing settings
    train_cfg=dict(pts=dict(
        grid_size=[512, 512, 1],
        voxel_size=voxel_size,
        point_cloud_range=point_cloud_range,
        out_size_factor=4,
        assigner=dict(
            type='HungarianAssigner3D',
            cls_cost=dict(type='FocalLossCost', weight=2.0),
            reg_cost=dict(type='BBox3DL1Cost', weight=0.06),
            rot_cost=dict(type='Rot3dCost', weight=5.0),
            iou_cost=dict(type='IoUCost', weight=0.0), # Fake cost. This is just to make it compatible with DETR head. 
            pc_range=point_cloud_range))))

dataset_type = 'ss3dDataset'
data_root = 'data/ss3d/'

file_client_args = dict(backend='disk')

ida_aug_conf = {
        "resize_lim": (0.48, 0.52),
        "final_dim": (600, 960),
        "bot_pct_lim": (0.0, 0.0),
        "rot_lim": (0.0, 0.0),
        "H": 1200,
        "W": 1920,
        "rand_flip": False,
    }

train_pipeline = [
    dict(type='LoadStereoImageFromFiles', to_float32=True),
    dict(type='LoadCustomAnnotations3D', with_bbox_3d=True, with_label_3d=True, with_part=True),
    dict(type='ResizeCropFlipImage', data_aug_conf = ida_aug_conf, training=True),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
    dict(type='PadMultiViewImage', size_divisor=32),
    dict(type='CustomFormatBundle3D'),
    dict(type='CustomCollect3D', keys=['gt_labels_3d', 'gt_bboxes_3d', 'gt_parts_3d', 'gt_embeddings', 'part_bboxes_3d', 'part_labels_3d', 'part_embeddings', 'img'])
]
test_pipeline = [
    dict(type='LoadStereoImageFromFiles', to_float32=True),
    dict(type='LoadCustomAnnotations3D', with_bbox_3d=True, with_label_3d=True, with_part=True),
    dict(type='ResizeCropFlipImage', data_aug_conf = ida_aug_conf, training=False),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
    dict(type='PadMultiViewImage', size_divisor=32),
    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(1600, 800),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(type='CustomFormatBundle3D'),
            dict(type='CustomCollect3D', keys=['gt_labels_3d', 'gt_bboxes_3d', 'gt_parts_3d', 'gt_embeddings', 'part_bboxes_3d', 'part_labels_3d', 'part_embeddings', 'img'])
        ])
]

data = dict(
    samples_per_gpu=2,
    workers_per_gpu=2,
    train=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=data_root + train_pkl_,
        pipeline=train_pipeline,
        classes=class_names,
        modality=input_modality,
        test_mode=False,
        use_valid_flag=True,
        # we use box_type_3d='LiDAR' in kitti and nuscenes dataset
        # and box_type_3d='Depth' in sunrgbd and scannet dataset.
        box_type_3d='LiDAR'),
    val=dict(type=dataset_type, pipeline=test_pipeline, ann_file=data_root + val_pkl_, classes=class_names, modality=input_modality),
    test=dict(type=dataset_type, pipeline=test_pipeline, ann_file=data_root + val_pkl_, classes=class_names, modality=input_modality))

optimizer = dict(
    type='AdamW', 
    lr=1.2e-4,
    paramwise_cfg=dict(
        custom_keys={
            'img_backbone': dict(lr_mult=0.5),
        }),
    weight_decay=0.01)

# optimizer_config = dict(type='Fp16OptimizerHook', loss_scale=512., grad_clip=dict(max_norm=35, norm_type=2))
optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2))

# learning policy
lr_config = dict(
    policy='CosineAnnealing',
    warmup='linear',
    warmup_iters=1000,
    warmup_ratio=1.0 / 3,
    min_lr_ratio=1e-3,
    )
total_epochs = 24
evaluation = dict(interval=25, pipeline=test_pipeline)
find_unused_parameters = False

checkpoint_config = dict(interval=6, max_keep_ckpts=3)

runner = dict(type='EpochBasedRunner', max_epochs=total_epochs)
load_from=None
resume_from=None
