import os
import time
from tqdm import tqdm
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image
from pyquaternion import Quaternion
import torch
from copy import deepcopy
import trimesh
import shutil

from mmcv.parallel import collate, scatter
from mmdet3d.apis import init_model
from mmdet3d.core import (Box3DMode, LiDARInstance3DBoxes)
from mmdet3d.datasets.pipelines import Compose

import argparse

def parse_args():
    parser = argparse.ArgumentParser(description='Inference for CODERS')
    parser.add_argument('--config', type=str, default='./projects/configs/coders/coders_ss3d_convnext_uvd.py', help='Path to the config file')
    parser.add_argument('--checkpoint', type=str, default='./ckpts/coders_ss3d_convnext.pth', help='Path to the model checkpoint')
    parser.add_argument('--sdf_path', type=str, default='./ckpts/coders_sdf', help='Path to the SDF model')
    parser.add_argument('--resolution', type=int, default=32, help='Resolution for the SDF model')
    parser.add_argument('--image_left', type=str, default='./assets/real_left.jpg', help='Path to the left image')
    parser.add_argument('--image_right', type=str, default='./assets/real_right.jpg', help='Path to the right image')
    parser.add_argument('--interocular_distance', type=float, default=13.0, help='Interocular distance')
    parser.add_argument('--cam_intrinsic', type=str, default='1437.19523514,0,955.62555885,0,1437.19523514,592.37124634,0,0,1', help='Camera intrinsic matrix flattened (9 values separated by comma)')
    return parser.parse_args()

args = parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

import importlib
plugin_dir = 'projects/mmdet3d_plugin/'
_module_dir = os.path.dirname(plugin_dir)
_module_dir = _module_dir.split('/')
_module_path = _module_dir[0]
for m in _module_dir[1:]:
    _module_path = _module_path + '.' + m

plg_lib = importlib.import_module(_module_path)

config = args.config
checkpoint = args.checkpoint

model = init_model(config, checkpoint, device=device)

from deepsdf.deepsdf import load_model
from deepsdf.utils import predict_sdf, extract_mesh
sdf_path = args.sdf_path

sdf_model, coords, grad_size_axis = load_model(sdf_path, device=device, resolution=args.resolution)

config_name = os.path.splitext(os.path.basename(config))[0]
timestamp = time.strftime("%Y%m%d_%H%M%S")
output_dir = os.path.join("inference_results", "single_mode", config_name , timestamp)
os.makedirs(output_dir, exist_ok=True)
mesh_dir = os.path.join(output_dir, "mesh")
os.makedirs(mesh_dir, exist_ok=True)
print(f"Create Output Dir: {output_dir}")

cfg = model.cfg
device = next(model.parameters()).device  # model device
test_pipeline = deepcopy(cfg.data.test.pipeline)
test_pipeline = Compose(test_pipeline)
box_type_3d = LiDARInstance3DBoxes
box_mode_3d = Box3DMode.LIDAR
input_dict = dict(
    box_type_3d=box_type_3d,
    box_mode_3d=box_mode_3d,
    img_fields=[],
    bbox3d_fields=[],
    pts_mask_fields=[],
    pts_seg_fields=[],
    bbox_fields=[],
    mask_fields=[],
    seg_fields=[])

image_paths = [args.image_left, args.image_right]

intrinsic_vals = [float(x) for x in args.cam_intrinsic.split(',')]
cam_intrinsic = np.array(intrinsic_vals).reshape(3,3)

intrinsic = cam_intrinsic
viewpad = np.eye(4)
viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
rightview = viewpad.copy()
intrinsics = [viewpad, rightview]

input_dict.update(
    image_id=0,
    interocular_distance=args.interocular_distance,
    img_filename=image_paths,
    intrinsics=intrinsics,
    ann_info=dict(
        gt_bboxes_2d=[],
        gt_labels_2d=[],
        gt_bboxes_3d=LiDARInstance3DBoxes([],
            box_dim=10,
            origin=(0.5, 0.5, 0.5)).convert_to(box_mode_3d),
        gt_labels_3d=[],
        gt_parts_3d=[],
        part_bboxes_3d=[],
        part_labels_3d=[],
        gt_embeddings=[],
        gt_voxels=[],
        part_embeddings=[],)
)

data = test_pipeline(input_dict)

data = collate([data], samples_per_gpu=1)
if next(model.parameters()).is_cuda:
    data = scatter(data, [device.index])[0]
else:
    data['img_metas'] = data['img_metas'][0].data
    data['img'] = data['img'][0].data

model.inference_single_mode = True

# forward the model
with torch.no_grad():
    scores, pred_class, pred_center, pred_dims, pred_matrix, pred_part_label, part_center, part_dim, embedding_preds, part_embedding_preds = model(return_loss=False, rescale=True, **data)

pred_class = pred_class.cpu().numpy()

Width, Height = 960, 600
mydpi=200
fig = plt.figure(figsize=(Width/mydpi,Height/mydpi),dpi=mydpi)
plt.axis('off')
plt.xlim(0,960)
plt.ylim(600,0)
ori_imgs = data['img_metas'][0][0]['ori_img']
ori_img = ori_imgs[0][...,[2,1,0]]
pil_image = Image.fromarray(np.uint8(ori_img))
pil_image = pil_image.resize((960, 600))
ori_img = np.array(pil_image)
plt.imshow(ori_img/255)

intrinsics = data['img_metas'][0][0]['intrinsics']
color_map = ['indianred', 'darkred', 'saddlebrown', 'darkgoldenrod', 'darkorange', 'olive', 'darkolivegreen', 'darkseagreen', 'darkgreen', 'black', 'steelblue', 'darkslateblue', 'indigo', 'darkmagenta', 'hotpink', 'orangered']

for i in range(pred_center.shape[0]):
    color = color_map[pred_class[i]]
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

        plt.plot(part_keypoint[0, [0,1,2,3,0]], part_keypoint[1, [0,1,2,3,0]], marker='.', color=color, linewidth=1, markersize='1')
        plt.plot(part_keypoint[0, [4,5,6,7,4]], part_keypoint[1, [4,5,6,7,4]], marker='.', color=color, linewidth=1, markersize='1')
        for j in range(4):
            plt.plot(part_keypoint[0, [j,j+4]], part_keypoint[1, [j,j+4]], marker='.', color=color, linewidth=1, markersize='1')

    keypoints = np.dot(intrinsics[0][:3, :3], keypoints.T[:])
    keypoints = keypoints[:2] / keypoints[-1]

    plt.plot(keypoints[0, [0,1,2,3,0]], keypoints[1, [0,1,2,3,0]], marker='.', color='red', linewidth=1, markersize='1')
    plt.plot(keypoints[0, [4,5,6,7,4]], keypoints[1, [4,5,6,7,4]], marker='.', color=color, linewidth=1, markersize='1')
    for j in range(4):
        plt.plot(keypoints[0, [j,j+4]], keypoints[1, [j,j+4]], marker='.', color='black', linewidth=1, markersize='1')

for i, src_path in enumerate(image_paths):
    side = "left" if i == 0 else "right"
    ext = os.path.splitext(src_path)[1]
    dst_path = os.path.join(output_dir, f"input_{side}{ext}")
    shutil.copy(src_path, dst_path)
    print(f"Copy Source Input Images.")

vis_path = os.path.join(output_dir, 'vis_bbox.png')
plt.savefig(vis_path)
print(f"Save Bbox Vis Result: {vis_path}")

fig_mesh = plt.figure(figsize=(Width/mydpi, Height/mydpi), dpi=mydpi)
plt.axis('off')
plt.xlim(0, 960)
plt.ylim(600, 0)
plt.imshow(ori_img/255)

for i, embedding_pred in enumerate(embedding_preds):
    sdf = predict_sdf(embedding_pred, coords, sdf_model)
    vertices, faces = extract_mesh(grad_size_axis, sdf)
    
    obj_mesh = trimesh.Trimesh(vertices, faces)
    obj_filename = f"object_{i:03d}.obj"
    obj_path = os.path.join(mesh_dir, obj_filename)
    trimesh.exchange.export.export_mesh(obj_mesh, obj_path, file_type='obj')
    
    rotation_matrix = pred_matrix[i].copy()
    front = np.array([0, 0, 1])
    w_front = np.dot(rotation_matrix[:3, :3], front)
    r_ax = w_front / np.linalg.norm(w_front)
    
    tx = Quaternion(axis=r_ax, radians=np.pi/2)
    rotation_matrix[:3, :3] = np.dot(tx.rotation_matrix, rotation_matrix[:3, :3])

    points, _ = trimesh.sample.sample_surface(obj_mesh, 5000)
    data = np.asarray(points)
    
    scale = pred_dims[i, 1] / (data[:, 0].max() - data[:, 0].min() + 1e-6)
    data *= scale
    
    data = np.dot(rotation_matrix, data.T[:]).T[:]
    data += pred_center[i]
    data = np.dot(intrinsics[0][:3, :3], data.T[:]) 
    data = data.T[np.argsort(-data.T[:, 2])].T 
    
    depth = data[-1]
    data = data[:2] / data[-1]
    
    plt.scatter(data[0], data[1], s=0.1, c=depth, cmap='rainbow', vmin=depth.min(), vmax=depth.max(), alpha=1.0)

    if pred_part_label[i] == 1:
        part_embedding_pred = part_embedding_preds[i]
        
        sdf_part = predict_sdf(part_embedding_pred, coords, sdf_model)
        vertices_part, faces_part = extract_mesh(grad_size_axis, sdf_part)
        
        part_mesh = trimesh.Trimesh(vertices_part, faces_part)
        part_filename = f"object_{i:03d}_part.obj"
        part_path = os.path.join(mesh_dir, part_filename)
        trimesh.exchange.export.export_mesh(part_mesh, part_path, file_type='obj')

        part_rotation_matrix = rotation_matrix.copy()
        top = np.array([0, 0, 1])
        w_top = np.dot(part_rotation_matrix[:3, :3], top)
        w_top = w_top / np.linalg.norm(w_top)
        
        front_p = np.array([1, 0, 0])
        w_front_p = np.dot(part_rotation_matrix[:3, :3], front_p)
        
        n_front = part_center[i] - pred_center[i]
        n_front = n_front - np.dot(n_front, w_top) * w_top

        l_w = np.linalg.norm(w_front_p)
        l_n = np.linalg.norm(n_front)
        cos_val = np.clip(np.dot(w_front_p, n_front) / (l_w * l_n + 1e-6), -1.0, 1.0)
        angle = np.arccos(cos_val)

        r_ax_p = np.cross(w_front_p, n_front)
        r_ax_p = r_ax_p / (np.linalg.norm(r_ax_p) + 1e-6)
        tx_p = Quaternion(axis=r_ax_p, radians=angle)
        part_rotation_matrix[:3, :3] = np.dot(tx_p.rotation_matrix, part_rotation_matrix[:3, :3])

        points_part, _ = trimesh.sample.sample_surface(part_mesh, 5000)
        data_part = np.asarray(points_part)

        scale_part = part_dim[i, 2] / (data_part[:, 2].max() - data_part[:, 2].min() + 1e-6)
        data_part *= scale_part
        
        data_part = np.dot(part_rotation_matrix, data_part.T[:]).T[:]
        data_part += part_center[i]
        data_part = np.dot(intrinsics[0][:3, :3], data_part.T[:])
        data_part = data_part.T[np.argsort(-data_part.T[:, 2])].T
        
        depth_part = data_part[-1]
        data_part = data_part[:2] / data_part[-1]
        
        plt.scatter(data_part[0], data_part[1], s=0.1, c=depth_part, cmap='rainbow', vmin=depth_part.min(), vmax=depth_part.max())

vis_mesh_path = os.path.join(output_dir, 'vis_mesh.png')
plt.savefig(vis_mesh_path)
print(f"Save Mesh Projected Image: {vis_mesh_path}")
print(f"All meshes are saved to: {mesh_dir}")