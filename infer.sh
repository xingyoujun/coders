#!/bin/bash

# Default arguments

# Convnext
CONFIG="./projects/configs/coders/coders_ss3d_convnext_uvd.py"
CHECKPOINT="./ckpts/coders_ss3d_convnext.pth"
# Dinov2
# CONFIG="./projects/configs/coders/coders_ss3d_dinov2_uvd.py"
# CHECKPOINT="./ckpts/coders_ss3d_dinov2.pth"

SDF_PATH="./ckpts/coders_sdf"
RESOLUTION=32
IMAGE_LEFT="./assets/real_left.jpg"
IMAGE_RIGHT="./assets/real_right.jpg"
INTEROCULAR_DISTANCE=13.0
CAM_INTRINSIC="1437.19523514,0,955.62555885,0,1437.19523514,592.37124634,0,0,1"

# Run inference
CUDA_VISIBLE_DEVICES=1 python inference.py \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --sdf_path "$SDF_PATH" \
    --resolution "$RESOLUTION" \
    --image_left "$IMAGE_LEFT" \
    --image_right "$IMAGE_RIGHT" \
    --interocular_distance "$INTEROCULAR_DISTANCE" \
    --cam_intrinsic "$CAM_INTRINSIC"
