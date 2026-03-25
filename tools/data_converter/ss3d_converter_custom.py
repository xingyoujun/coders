import mmcv
import numpy as np
import os
from os import path as osp
from glob import glob

def create_ss3d_infos(root_path):
    """
    Create info file of ss3d dataset.

    Given the raw data, generate its related info file in pkl format.
    
    """
    left_image_dir = os.path.join(root_path,'custom_data_left', 'images')
    right_image_dir = os.path.join(root_path,'custom_data_right', 'images')
    
    left_image_paths = glob(os.path.join(left_image_dir, "*png"))
    right_image_paths = glob(os.path.join(right_image_dir, "*png"))
    left_image_paths.sort()
    right_image_paths.sort()
    
    assert len(left_image_paths) == len(right_image_paths)
    print('total imgs num: {}'.format(len(left_image_paths)))

    s3d_train_infos = []
    s3d_val_infos = []
    split = -1

    for idx in mmcv.track_iter_progress(range(len(left_image_paths))):
        l_img_path = left_image_paths[idx]

        l_cam_K = np.array([[1498.86373355, 0, 956.63023758], [0, 1498.86373355, 603.81903076], [0, 0, 1]]).reshape(3,3)
        l_cam_R_w2c = np.eye(3).reshape(3,3)
        l_cam_t_w2c = np.zeros(3)

        r_img_path = right_image_paths[idx]
        assert l_img_path[-10:] == r_img_path[-10:]

        r_cam_K = np.array([[1498.86373355, 0, 956.63023758,], [0, 1498.86373355, 603.81903076], [0, 0, 1]]).reshape(3,3)
        r_cam_R_w2c = np.eye(3).reshape(3,3)
        r_cam_t_w2c = np.zeros(3)

        interocular_distance = 13

        r_cam_t_w2c[1] -= interocular_distance
        
        mmcv.check_file_exist(l_img_path)
        mmcv.check_file_exist(r_img_path)

        info = {
            'image_id': idx,
            'cams': dict(),
            'interocular_distance': interocular_distance,
            'timestamp': 0,
        }

        info['cams']['CAM_LEFT'] = {
            'image_path': l_img_path,
            'cam_intrinsic': l_cam_K,
            'cam_R_w2c': l_cam_R_w2c,
            'cam_t_w2c': l_cam_t_w2c,
        }

        info['cams']['CAM_RIGHT'] = {
            'image_path': r_img_path,
            'cam_intrinsic': r_cam_K,
            'cam_R_w2c': r_cam_R_w2c,
            'cam_t_w2c': r_cam_t_w2c,
        }
        
        info['gt_labels'] = np.array([]).view('long').reshape(-1)
        info['gt_2d_boxes'] = np.array([]).view('float32').reshape(-1,4)
        info['gt_3d_boxes'] = np.array([]).view('float32').reshape(-1,21)
        info['gt_parts'] = np.array([]).view('long').reshape(-1)
        info['gt_embeddings'] = np.array([]).view('float32').reshape(-1,128)
        
        # Reserved
        info['part_labels'] =  [np.array([]).view('long').reshape(-1)]
        info['part_boxes'] = [np.array([]).view('float32').reshape(-1,6)]
        info['part_embeddings'] = [np.array([]).view('float32').reshape(-1,64)]
            
        if idx < split:
            s3d_train_infos.append(info)
        else:
            s3d_val_infos.append(info)

    print('train sample: {}, val sample: {}'.format(len(s3d_train_infos), len(s3d_val_infos)))
    data = dict(infos=s3d_train_infos)
    info_path = osp.join(root_path,'custom_infos_train.pkl')
    mmcv.dump(data, info_path)
    data = dict(infos=s3d_val_infos)
    info_path = osp.join(root_path,'custom_infos_val.pkl')
    mmcv.dump(data, info_path)


if __name__ == "__main__":
    create_ss3d_infos("./data/custom")
