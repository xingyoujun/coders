import mmcv
import numpy as np
import os
from pycocotools.coco import COCO
from os import path as osp
from pyquaternion import Quaternion
from scipy.spatial.transform import Rotation
import math
import pdb

ss3d_categories = ["banana", "book", "bottle", "bowl", "carrot", "corn", "cucumber", "cup", "dish", "fork", "knife", "lbox", "orange", "sbox", "scissor", "spoon"]

full_symmetry = ['_s', 'bottle', 'bowl', 'cup', 'dish', 'orange']

with_ori = ['fork', 'knife', 'scissor', 'spoon']

loc_max = [0,0,0,0,-1,200]

def create_ss3d_infos(root_path, split_name, debug_num=20):
    """
    Create info file of ss3d dataset.

    Given the raw data, generate its related info file in pkl format.
    
    """
    json_name = "coco_annotations.json"

    left_dataset = COCO(os.path.join(root_path, f'ss3d_{split_name}', 's3d_data_left', json_name))
    right_dataset = COCO(os.path.join(root_path, f'ss3d_{split_name}', 's3d_data_right', json_name))
    assert len(left_dataset.imgs) == len(right_dataset.imgs)
    print('total imgs num: {}'.format(len(left_dataset.imgs)))
    
    object_embeddings_dict = np.load(os.path.join(root_path,'object_embeddings.npy'),allow_pickle=True).item()
    print('total objects num: {}'.format(len(object_embeddings_dict)))

    s3d_infos = []

    for image_id in mmcv.track_iter_progress(range(debug_num)):
        l_image = left_dataset.imgs[image_id]
        l_annos = left_dataset.getAnnIds(image_id)
        l_annos = left_dataset.loadAnns(l_annos)
        l_img_path = os.path.join(root_path, f'ss3d_{split_name}', 's3d_data_left', l_image['file_name'])

        l_cam_K = np.array(l_image['cam_K']).reshape(3,3)
        l_cam_R_w2c = np.array(l_image['cam_R_w2c']).reshape(3,3)
        l_cam_t_w2c = np.array(l_image['cam_t_w2c'])

        r_image = right_dataset.imgs[image_id]
        r_annos = right_dataset.getAnnIds(image_id)
        r_annos = right_dataset.loadAnns(r_annos)
        r_img_path = os.path.join(root_path, f'ss3d_{split_name}', 's3d_data_right', r_image['file_name'])

        r_cam_K = np.array(r_image['cam_K']).reshape(3,3)
        r_cam_R_w2c = np.array(r_image['cam_R_w2c']).reshape(3,3)
        r_cam_t_w2c = np.array(r_image['cam_t_w2c'])

        if 'interocular_distance' in l_image:
            interocular_distance = l_image['interocular_distance']
        else:
            interocular_distance = 13

        r_cam_t_w2c[1] -= interocular_distance
        
        mmcv.check_file_exist(l_img_path)
        mmcv.check_file_exist(r_img_path)

        info = {
            'image_id': image_id,
            'cams': dict(),
            'interocular_distance': interocular_distance,
            'timestamp': l_image['date_captured'],
        }

        l_obj = np.array([b['object_name'] for b in l_annos])
        r_obj = np.array([b['object_name'] for b in r_annos])

        tmp = []
        for idx, l_anno in enumerate(l_annos):
            if l_anno['object_name'] in r_obj:
                tmp.append(l_anno)
        l_annos = tmp
        tmp = []
        for idx, r_anno in enumerate(r_annos):
            if r_anno['object_name'] in l_obj:
                tmp.append(r_anno)
        r_annos = tmp

        l_obj = np.array([b['object_name'] for b in l_annos])
        r_obj = np.array([b['object_name'] for b in r_annos])
        if (l_obj != r_obj).sum() != 0:
            pdb.set_trace()
        
        labels = np.array([b['category_id'] for b in l_annos])
        bboxes_2d_left = np.array([b['bbox'] for b in l_annos]).reshape(-1, 4)
        bboxes_2d_left[:,2:] += bboxes_2d_left[:,:2]
        bboxes_2d_right = np.array([b['bbox'] for b in r_annos]).reshape(-1, 4)
        bboxes_2d_right[:,2:] += bboxes_2d_right[:,:2]
        bboxes_2d = np.concatenate((bboxes_2d_left,bboxes_2d_right),axis=-1)
        locs = np.array([b['center'] for b in l_annos]).reshape(-1, 3)

        if len(locs) != 0:
            loc_max[0] = max(max(locs[...,0]), loc_max[0])
            loc_max[1] = min(min(locs[...,0]), loc_max[1])
            loc_max[2] = max(max(locs[...,1]), loc_max[2])
            loc_max[3] = min(min(locs[...,1]), loc_max[3])
            loc_max[4] = max(max(locs[...,2]), loc_max[4])
            loc_max[5] = min(min(locs[...,2]), loc_max[5])

        dims = np.array([b['dimensions'] for b in l_annos]).reshape(-1, 3)
        rots = np.array([Quaternion(b['orientation']).rotation_matrix for b in l_annos]).reshape(-1, 3, 3)
        
        # wash data
        rotation_matrixs = []
        # flag = []
        for i in range(rots.shape[0]):
            rot = rots[i]
            loc = locs[i]            
            w_center = loc - l_cam_t_w2c
            w_center = np.dot(l_cam_R_w2c.T, w_center)
            w_cam = np.dot(l_cam_R_w2c.T, -l_cam_t_w2c)

            rotation_matrix = np.dot(l_cam_R_w2c.T,rot)

            top = np.array([0,0,1])
            w_top = np.dot(rotation_matrix, top)
            l_w=np.sqrt(w_top.dot(w_top))
            cos = np.dot(w_top, np.array([0,0,1])) / (l_w)
            t_angle=np.arccos(cos)

            r_ax = np.cross(w_top,np.array([0,0,1]))
            r_ax = r_ax / np.sqrt(np.dot(r_ax,r_ax))
            tx = Quaternion(axis=r_ax, radians=t_angle)
            rotation_matrix = np.dot(tx.rotation_matrix, rotation_matrix)
        
            top = np.array([0,0,1])
            w_top = np.dot(rotation_matrix, top)
            front = np.array([1,0,0])
            w_front = np.dot(rotation_matrix, front)
            n_front = w_center - w_cam
            n_front = n_front - np.dot(n_front, w_top) * w_top
            
            l_w=np.sqrt(w_front.dot(w_front))
            l_n=np.sqrt(n_front.dot(n_front))
            cos=w_front.dot(n_front)/(l_w*l_n)
            angle=np.arccos(cos)

            r_ax = np.cross(w_front,n_front)
            r_ax = r_ax / np.sqrt(np.dot(r_ax,r_ax))

            if any(word in l_obj[i] for word in full_symmetry):
                if 'dish' in l_obj[i]:
                    if '_b' in l_obj[i]:
                        sym = 2
                    elif '_a' in l_obj[i]:
                        sym = 3
                    else:
                        sym = 1
                else:
                    sym = 1
            elif '_b' in l_obj[i]:
                sym = 2
            elif any(word in l_obj[i] for word in with_ori):
                sym = 4
            else:
                sym = 3

            if sym == 1:
                dims[i, 0:2] = (dims[i, 0] + dims[i, 1]) / 2
                tx = Quaternion(axis=r_ax, radians=angle)
                rotation_matrix = np.dot(tx.rotation_matrix, rotation_matrix)
            elif sym == 2:
                dims[i, 0:2] = (dims[i, 0] + dims[i, 1]) / 2
                tx = Quaternion(axis=r_ax, radians=np.pi/2)
                while(angle > np.pi/4):
                    rotation_matrix = np.dot(tx.rotation_matrix, rotation_matrix)
                    w_front = np.dot(rotation_matrix, front)
                    l_w = np.sqrt(np.dot(w_front, w_front))
                    cos = np.dot(w_front, n_front) / (l_w * l_n)
                    angle = np.arccos(cos)
            elif sym == 3:
                tx = Quaternion(axis=r_ax, radians=np.pi)
                while(angle > np.pi/2):
                    rotation_matrix = np.dot(tx.rotation_matrix, rotation_matrix)
                    w_front = np.dot(rotation_matrix, front)
                    l_w = np.sqrt(np.dot(w_front, w_front))
                    cos = np.dot(w_front, n_front) / (l_w * l_n)
                    angle = np.arccos(cos)
                    
            rotation_matrix = np.dot(l_cam_R_w2c, rotation_matrix)
            rotation_matrixs.append(rotation_matrix)

        if len(rotation_matrixs) == 0:
            rots = np.array([], dtype=np.float32).reshape(-1,3,3)
        else:
            rots = np.stack(rotation_matrixs, axis=0)
        
        x_raw = rots[:, :, 0]  # col x
        y_raw = rots[:, :, 1]  # col y
        z_raw = rots[:, :, 2]  # col y
        boxes_3d = np.concatenate([locs, dims, x_raw, y_raw, z_raw], axis=1)

        mask_flags = []
        # l_mask = np.zeros((600,960), dtype=int)
        # r_mask = np.zeros((600,960), dtype=int)
        for idx in range(len(l_annos)):
            mask_flag = True
            # rle = l_annos[idx]['segmentation']['counts']
            # assert sum(rle) == l_annos[idx]['segmentation']['size'][0] * l_annos[idx]['segmentation']['size'][1]
            # tmp = left_dataset.annToMask(l_annos[idx]) == 1
            # if tmp.sum() < 50:
            #     mask_flag = False
            
            # rle = r_annos[idx]['segmentation']['counts']
            # assert sum(rle) == r_annos[idx]['segmentation']['size'][0] * r_annos[idx]['segmentation']['size'][1]
            # tmp = right_dataset.annToMask(r_annos[idx]) == 1
            # if tmp.sum() < 50:
            #     mask_flag = False

            mask_flags.append(mask_flag)

        if len(mask_flags) == 0:
            mask_flags = np.array([]).astype(np.long)
        else:
            mask_flags = np.stack(mask_flags, axis=0)
        
        gt_labels = []
        gt_2d_boxes = []
        gt_3d_boxes = []
        gt_parts = []
        gt_embeddings = []
        gt_sym_matrixs = []
        part_boxes = []
        part_labels = []
        part_embeddings = []
        l_obj = l_obj[mask_flags]
        boxes_3d = boxes_3d[mask_flags]
        labels = labels[mask_flags]
        bboxes_2d = bboxes_2d[mask_flags]
        
        part_centers = []
        part_dimensions = []
        part_orientations = []
        part_names = []
        for i in range(len(mask_flags)):
            if mask_flags[i]:
                part_centers.append(l_annos[i]['part_center'])
                part_dimensions.append(l_annos[i]['part_dimensions'])
                part_orientations.append(l_annos[i]['part_orientation'])
                part_names.append(l_annos[i]['part_name'])

        assert len(l_obj) == len(bboxes_2d) == len(labels) == len(boxes_3d) == len(part_centers)
        for idx, name in enumerate(l_obj):
            if 'part' not in name:
                gt_labels.append(labels[idx])
                gt_2d_boxes.append(bboxes_2d[idx])
                part_center = part_centers[idx]
                part_dimension = part_dimensions[idx]
                part_name = part_names[idx]
                with_part = False
                if len(part_center) != 0:
                    if 'cup' in name:
                        cup_part_name =  name.replace('cup', 'cup_part')
                        if cup_part_name in l_obj:
                            with_part = True
                    elif 'book' in name:
                        with_part = False
                    else:
                        with_part = True
                
                if with_part:
                    gt_parts.append(1)
                    part_label = [labels[idx]] * len(part_center)
                    res = np.concatenate([part_center - boxes_3d[idx][:3], part_dimension], axis=1)
                    # only one part at most
                    gt_box = np.concatenate([boxes_3d[idx], res[0]], axis=0)
                    part_embedding = [object_embeddings_dict[p_name] for p_name in part_name]
                    embedding = np.concatenate([object_embeddings_dict[name], object_embeddings_dict[part_name[0]]], axis=0)
                    gt_3d_boxes.append(gt_box)
                    gt_embeddings.append(embedding)
                else:
                    gt_parts.append(0)
                    part_label = np.array([], dtype=labels.dtype).reshape(-1)
                    res = np.array([0,0,0,1,1,1]) # for size use 1 log(1) == 0
                    gt_box = np.concatenate([boxes_3d[idx], res], axis=0)
                    embedding = np.concatenate([object_embeddings_dict[name], np.zeros(64).astype(np.float32)], axis=0)
                    gt_3d_boxes.append(gt_box)
                    gt_embeddings.append(embedding)
                    
                part_labels.append(np.array(part_label, dtype=labels.dtype).reshape(-1))
        gt_labels = np.array(gt_labels)
        gt_2d_boxes = np.array(gt_2d_boxes)
        gt_3d_boxes = np.array(gt_3d_boxes)
        gt_parts = np.array(gt_parts)
        gt_embeddings = np.array(gt_embeddings)

        info['cams']['CAM_LEFT'] = {
            'image_path': l_img_path,
            'cam_intrinsic': l_cam_K,
            'cam_R_w2c': l_cam_R_w2c,
            'cam_t_w2c': l_cam_t_w2c,
            #'mask': l_mask,
        }

        info['cams']['CAM_RIGHT'] = {
            'image_path': r_img_path,
            'cam_intrinsic': r_cam_K,
            'cam_R_w2c': r_cam_R_w2c,
            'cam_t_w2c': r_cam_t_w2c,
            #'mask': r_mask,
        }
        
        if len(gt_3d_boxes) != 0:
            info['gt_labels'] = gt_labels
            info['gt_2d_boxes'] = gt_2d_boxes.astype(np.float32)
            info['gt_3d_boxes'] = gt_3d_boxes
            info['gt_parts'] = gt_parts
            info['gt_embeddings'] = gt_embeddings.astype(np.float32)
            
            # Reserved
            info['part_labels'] =  [np.array([]).view('long').reshape(-1)]
            info['part_boxes'] = [np.array([]).view('float32').reshape(-1,6)]
            info['part_embeddings'] = [np.array([]).view('float32').reshape(-1,64)]
        
        else:
            info['gt_labels'] = np.array([]).view('long').reshape(-1)
            info['gt_2d_boxes'] = np.array([]).view('float32').reshape(-1,8)
            info['gt_3d_boxes'] = np.array([]).view('float32').reshape(-1,21)
            info['gt_parts'] = np.array([]).view('long').reshape(-1)
            info['gt_embeddings'] = np.array([]).view('float32').reshape(-1,128)
            
            # Reserved
            info['part_labels'] =  [np.array([]).view('long').reshape(-1)]
            info['part_boxes'] = [np.array([]).view('float32').reshape(-1,6)]
            info['part_embeddings'] = [np.array([]).view('float32').reshape(-1,64)]

        s3d_infos.append(info)

    print('{} sample: {}'.format(split_name, len(s3d_infos)))
    print(loc_max)
    data = dict(infos=s3d_infos)
    info_path = osp.join(root_path, f'ss3d_infos_{split_name}_debug.pkl')
    mmcv.dump(data, info_path)

if __name__ == "__main__":
    create_ss3d_infos("./data/ss3d", "train")
    create_ss3d_infos("./data/ss3d", "val")
