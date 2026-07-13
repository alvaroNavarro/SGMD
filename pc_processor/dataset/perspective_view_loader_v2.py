
import numpy as np
import torch
from torch.utils.data import Dataset
from pc_processor.dataset.preprocess import augmentor
from torchvision import transforms
import matplotlib.pyplot as plt
import os
import yaml
import cv2

from PIL import Image

class semanticKITTI_refine_PerspectiveViewLoader(Dataset):
    def __init__(self, dataset, config, data_len=-1, is_train=True, pcd_aug=False, img_aug=False, use_padding=False,
                 return_uproj=False, max_points=150000):
        self.dataset = dataset
        self.config = config
        self.is_train = is_train
        self.pcd_aug = pcd_aug
        self.img_aug = img_aug
        self.data_len = data_len
        self.use_padding = use_padding

        self.i = 0

        if not self.is_train:
            self.pcd_aug = False
            self.img_aug = False
        augment_params = augmentor.AugmentParams()
        augment_config = self.config['augmentation']

        if self.pcd_aug:
            augment_params.setFlipProb(
                p_flipx=augment_config['p_flipx'], p_flipy=augment_config['p_flipy'])
            augment_params.setTranslationParams(
                p_transx=augment_config['p_transx'], trans_xmin=augment_config[
                    'trans_xmin'], trans_xmax=augment_config['trans_xmax'],
                p_transy=augment_config['p_transy'], trans_ymin=augment_config[
                    'trans_ymin'], trans_ymax=augment_config['trans_ymax'],
                p_transz=augment_config['p_transz'], trans_zmin=augment_config[
                    'trans_zmin'], trans_zmax=augment_config['trans_zmax'])
            augment_params.setRotationParams(
                p_rot_roll=augment_config['p_rot_roll'], rot_rollmin=augment_config[
                    'rot_rollmin'], rot_rollmax=augment_config['rot_rollmax'],
                p_rot_pitch=augment_config['p_rot_pitch'], rot_pitchmin=augment_config[
                    'rot_pitchmin'], rot_pitchmax=augment_config['rot_pitchmax'],
                p_rot_yaw=augment_config['p_rot_yaw'], rot_yawmin=augment_config[
                    'rot_yawmin'], rot_yawmax=augment_config['rot_yawmax'])
            self.augmentor = augmentor.Augmentor(augment_params)
        else:
            self.augmentor = None

        if self.img_aug:
            self.img_jitter = transforms.ColorJitter(
                *augment_config["img_jitter"])
        else:
            self.img_jitter = None

        projection_config = self.config['sensor']

        if self.use_padding:
            h_pad = projection_config["h_pad"]
            w_pad = projection_config["w_pad"]
            self.pad = transforms.Pad((w_pad, h_pad))
        else:
            h_pad = 0
            w_pad = 0

        self.return_uproj = return_uproj
        self.max_points = max_points

        
    def __getitem__(self, index):
        # -------------------------------------------------
        # 1. LOAD DATA
        # -------------------------------------------------
        pointcloud, sem_label, _ = self.dataset.loadDataByIndex(index)

        if self.pcd_aug:
            pointcloud = self.augmentor.doAugmentation(pointcloud)

        image = self.dataset.loadImage(index)
        if self.img_aug:
            image = self.img_jitter(image)
        image = np.array(image)

        seq_id, frame_id = self.dataset.parsePathInfoByIndex(index)
        pose = self.dataset.getPose(seq_id, frame_id)

        # -------------------------------------------------
        # 2. PROJECT LiDAR → IMAGE
        # -------------------------------------------------
        mapped_pointcloud, keep_mask = self.dataset.mapLidar2Camera(
            seq_id, pointcloud[:, :3], image.shape[1], image.shape[0]
        )
        mapped_pointcloud = mapped_pointcloud.astype(np.int32)

        # Índices consistentes (clave)
        valid_idx = np.where(keep_mask)[0]

        # Subconjunto consistente
        points = pointcloud[valid_idx]             # (N,4)
        labels = sem_label[valid_idx]              # (N,)
        depth_all = np.linalg.norm(pointcloud[:, :3], axis=1)
        depths = depth_all[valid_idx]              # (N,)
        pixels = mapped_pointcloud                # (N,2)

        # -------------------------------------------------
        # 3. FILTRO ESPACIAL (bounds después del recorte)
        # -------------------------------------------------
        after_h = image.shape[0] - 2 * self.config['sensor']['h_pad']
        after_w = image.shape[1] - 2 * self.config['sensor']['w_pad']

        image = image[:after_h, :after_w, :]

        mask = (
            (pixels[:, 0] > 0) & (pixels[:, 0] < after_h) &
            (pixels[:, 1] > 0) & (pixels[:, 1] < after_w)
        )

        # Aplicar MISMO filtro a TODO
        pixels = pixels[mask]
        points = points[mask]
        labels = labels[mask]
        depths = depths[mask]

        # -------------------------------------------------
        # 4. CROP REGIÓN VÁLIDA
        # -------------------------------------------------
        u_min, u_max, v_min, v_max = self.dataset.get_valid_crop_region(pixels, image.shape)

        img_crop, pixels_crop, keep_crop_idx = self.dataset.crop_image_and_pixels(
            image, pixels, u_min, u_max, v_min, v_max
        )

        # IMPORTANTE: sincronizar índices
        points = points[keep_crop_idx]
        labels = labels[keep_crop_idx]
        depths = depths[keep_crop_idx]

        # -------------------------------------------------
        # 5. RESIZE
        # -------------------------------------------------
        img_final, pixels_final, keep_resize_idx = self.dataset.resize_to_fixed_size(
            img_crop, pixels_crop
        )

        # sincronizar otra vez
        points = points[keep_resize_idx]
        labels = labels[keep_resize_idx]
        depths = depths[keep_resize_idx]

        # -------------------------------------------------
        # 6. NORMALIZACIÓN
        # -------------------------------------------------
        img_final = img_final.astype(np.float32) / 255.0

        # -------------------------------------------------
        # 7. CHECK CRÍTICO (anti-bug)
        # -------------------------------------------------
        assert pixels_final.shape[0] == points.shape[0]
        assert pixels_final.shape[0] == labels.shape[0]
        assert pixels_final.shape[0] == depths.shape[0]

        # -------------------------------------------------
        # 8. PROYECCIÓN FINAL A GRID
        # -------------------------------------------------
        H, W = img_final.shape[:2]

        x = np.clip(pixels_final[:, 0], 0, H - 1)
        y = np.clip(pixels_final[:, 1], 0, W - 1)

        proj_xyzi = np.zeros((H, W, points.shape[1]), dtype=np.float32)
        proj_depth = np.zeros((H, W), dtype=np.float32)
        proj_label = np.zeros((H, W), dtype=np.int32)
        proj_mask = np.zeros((H, W), dtype=np.int32)

        proj_xyzi[x, y] = points
        proj_depth[x, y] = depths
        proj_label[x, y] = self.dataset.labelMapping(labels)
        proj_mask[x, y] = 1

        # -------------------------------------------------
        # 9. UNPROJECTED DATA
        # -------------------------------------------------
        unproj_keep_poincloud = torch.full((self.max_points, 4), -1.0, dtype=torch.float)
        unproj_keep_poincloud[:points.shape[0]] = torch.from_numpy(points)

        unproj_sem_label = torch.full((self.max_points,), -1, dtype=torch.int32)
        unproj_sem_label[:labels.shape[0]] = torch.from_numpy(self.dataset.labelMapping(labels))

        unproj_mapped_pointcloud = torch.full((self.max_points, 2), -1, dtype=torch.long)
        unproj_mapped_pointcloud[:pixels_final.shape[0]] = torch.from_numpy(pixels_final)

        # -------------------------------------------------
        # 10. TENSORES
        # -------------------------------------------------
        image_tensor = torch.from_numpy(img_final)
        proj_xyzi_tensor = torch.from_numpy(proj_xyzi)
        proj_depth_tensor = torch.from_numpy(proj_depth)
        proj_label_tensor = torch.from_numpy(proj_label)
        proj_mask_tensor = torch.from_numpy(proj_mask)

        proj_tensor = torch.cat(
            (
                proj_depth_tensor.unsqueeze(0),
                proj_xyzi_tensor.permute(2, 0, 1),
                image_tensor.permute(2, 0, 1),
                proj_mask_tensor.float().unsqueeze(0),
                proj_label_tensor.float().unsqueeze(0),
            ),
            dim=0
        )

        # -------------------------------------------------
        # 11. RETURN
        # -------------------------------------------------
        n_points = points.shape[0]

        if self.use_padding:
            proj_tensor = self.pad(proj_tensor)

        return (
            proj_tensor[:8],
            proj_tensor[8],
            proj_tensor[9],
            unproj_mapped_pointcloud,
            unproj_keep_poincloud,
            unproj_sem_label,
            n_points,
            {
                "seq_id": int(seq_id),
                "frame_id": int(frame_id),
                "pose": torch.from_numpy(pose.astype(np.float32)),
            }
        )

    def __len__(self):
        if self.data_len > 0 and self.data_len < len(self.dataset):
            return self.data_len
        else:
            return len(self.dataset)
