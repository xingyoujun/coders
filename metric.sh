#!/bin/bash

CUDA_VISIBLE_DEVICES=0 tools/dist_test.sh projects/configs/coders/coders_ss3d_convnext_uvd.py ./ckpts/coders_ss3d_convnext.pth 1 28401 --eval bbox --vis 0
# CUDA_VISIBLE_DEVICES=0 tools/dist_test.sh projects/configs/coders/coders_ss3d_dinov2_uvd.py ./ckpts/coders_ss3d_dinov2.pth 1 28401 --eval bbox --vis 5