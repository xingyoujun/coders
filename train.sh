#!/bin/bash

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 tools/dist_train.sh projects/configs/coders/coders_ss3d_convnext_uvd.py 6 --work-dir work_dirs/coders_ss3d_convnext_uvd
# CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 tools/dist_train.sh projects/configs/coders/coders_ss3d_dinov2_uvd.py 6 --work-dir work_dirs/coders_ss3d_dinov2_uvd
