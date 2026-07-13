import os
import yaml
import numpy as np
from PIL import Image

import matplotlib.pyplot as plt

class SemanticKittiPrediction(object):
    def __init__(self, root, sequences):
        self.root = root
        self.sequences = sequences
        self.sequences.sort()  # sort seq id

        if os.path.isdir(self.root):
            print("Dataset found: {}".format(self.root))
        else:
            raise ValueError("dataset not found: {}".format(self.root))

        self.label_files = []

        for seq in self.sequences:
            # format seq id
            seq = "{0:02d}".format(int(seq))
            print("parsing seq {}...".format(seq))

            label_path = os.path.join(self.root, seq, "predictions")
            label_files = [os.path.join(label_path, f)
                           for f in os.listdir(label_path) if ".label" in f]

            self.label_files.extend(label_files)

        self.label_files.sort()
        print("Using {} pointclouds predictions from sequences {}".format(
            len(self.label_files), self.sequences))

    def loadLabelByIndex(self, index):
        sem_label, inst_label = self.readLabel(self.label_files[index])
        return sem_label, inst_label

    @staticmethod
    def readLabel(path):
        label = np.fromfile(path, dtype=np.int32)
        sem_label = label & 0xFFFF  # semantic label in lower half
        inst_label = label >> 16  # instance id in upper half
        return sem_label, inst_label

    def __len__(self):
        return len(self.label_files)

class SemanticKitti(object):
    def __init__(self, root,  # directory where data is
                 sequences,  # sequences for this data (e.g. [1,3,4,6])
                 config_path,  # directory of config file
                 has_image=True,
                 has_pcd=True,
                 has_label=True):
        self.root = root
        self.sequences = sequences
        self.sequences.sort()  # sort seq id
        self.has_label = has_label
        self.has_image = has_image
        self.has_pcd = has_pcd

        # check file exists
        if os.path.isfile(config_path):
            self.data_config = yaml.safe_load(open(config_path, "r"))
        else:
            raise ValueError("config file not found: {}".format(config_path))

        if os.path.isdir(self.root):
            print("Dataset found: {}".format(self.root))
        else:
            raise ValueError("dataset not found: {}".format(self.root))

        self.pointcloud_files = []
        self.label_files = []
        self.image_files = []
        self.proj_matrix = {}
        self.poses = {}
        self.fov_left = -45 / 180.0 * np.pi
        self.fov_right = 45 / 180.0 * np.pi

        for seq in self.sequences:
            # format seq id
            seq = "{0:02d}".format(int(seq))
            print("parsing seq {}...".format(seq))

            # get file list from path
            pointcloud_path = os.path.join(self.root, seq, "velodyne")
            pointcloud_files = [os.path.join(pointcloud_path, f) for f in os.listdir(
                pointcloud_path) if ".bin" in f]

            if self.has_label:
                label_path = os.path.join(self.root, seq, "labels")
                label_files = [os.path.join(label_path, f)
                               for f in os.listdir(label_path) if ".label" in f]
            if self.has_image:
                image_path = os.path.join(self.root, seq, "image_2")
                image_files = [os.path.join(image_path, f) for f in os.listdir(
                    image_path) if ".png" in f]

            if self.has_pcd:
                if self.has_label:
                    assert (len(pointcloud_files) == len(label_files))
                if self.has_image:
                    assert (len(pointcloud_files) == len(image_files))

            self.pointcloud_files.extend(pointcloud_files)
            if self.has_label:
                self.label_files.extend(label_files)
            if self.has_image:
                self.image_files.extend(image_files)

            # load calibration file
            if self.has_image:
                calib_path = os.path.join(self.root, seq, "calib.txt")
                calib = self.read_calib(calib_path)
                proj_matrix = np.matmul(calib["P2"], calib["Tr"])
                self.proj_matrix[seq] = proj_matrix

            pose_path = os.path.join(self.root, seq, "poses.txt")
            if os.path.isfile(pose_path):
                self.poses[seq] = self.read_poses(pose_path)

        # sort for correspondance
        if self.has_pcd:
            self.pointcloud_files.sort()
        if self.has_label:
            self.label_files.sort()
        if self.has_image:
            self.image_files.sort()
        print("Using {} pointclouds from sequences {}".format(
            len(self.pointcloud_files), self.sequences))

        # load config -------------------------------------
        # get color map
        sem_color_map = self.data_config["color_map"]
        max_sem_key = 0
        for k, v in sem_color_map.items():
            if k + 1 > max_sem_key:
                max_sem_key = k + 1
        self.sem_color_lut = np.zeros((max_sem_key + 100, 3), dtype=np.float32)
        for k, v in sem_color_map.items():
            self.sem_color_lut[k] = np.array(v, np.float32) / 255.0

        sem_color_inv_map = self.data_config["color_map_inv"]
        max_sem_key = 0
        for k, v in sem_color_inv_map.items():
            if k + 1 > max_sem_key:
                max_sem_key = k + 1
        self.sem_color_lut_inv = np.zeros((max_sem_key + 100, 3), dtype=np.float32)
        for k, v in sem_color_inv_map.items():
            self.sem_color_lut_inv[k] = np.array(v, np.float32) / 255.0

        self.inst_color_map = np.random.uniform(
            low=0.0, high=1.0, size=(10000, 3))

        # get learning class map
        # map unused classes to used classes
        learning_map = self.data_config["learning_map"]
        max_key = 0
        for k, v in learning_map.items():
            if k > max_key:
                max_key = k
        # +100 hack making lut bigger just in case there are unknown labels
        self.class_map_lut = np.zeros((max_key + 100), dtype=np.int32)
        for k, v in learning_map.items():
            self.class_map_lut[k] = v
        # learning map inv
        learning_map = self.data_config["learning_map_inv"]
        max_key = 0
        for k, v in learning_map.items():
            if k > max_key:
                max_key = k
        # +100 hack making lut bigger just in case there are unknown labels
        self.class_map_lut_inv = np.zeros((max_key + 100), dtype=np.int32)
        for k, v in learning_map.items():
            self.class_map_lut_inv[k] = v

        # compute ignore class by content ratio
        cls_content = self.data_config["content"]
        content = np.zeros(len(self.data_config["learning_map_inv"]), dtype=np.float32)
        for cl, freq in cls_content.items():
            x_cl = self.class_map_lut[cl]
            content[x_cl] += freq
        self.cls_freq = content

        self.mapped_cls_name = self.data_config["mapped_class_name"]

    @staticmethod
    def read_calib(calib_path):
        """
        :param calib_path: Path to a calibration text file.
        :return: dict with calibration matrices.
        """
        calib_all = {}
        with open(calib_path, 'r') as f:
            for line in f.readlines():
                if line == '\n':
                    break
                key, value = line.split(':', 1)
                calib_all[key] = np.array([float(x) for x in value.split()])

        # reshape matrices
        calib_out = {}
        # 3x4 projection matrix for left camera
        #calib_out['P2'] = calib_all['P2'].reshape(3, 4)
        #calib_out['Tr'] = np.identity(4)  # 4x4 matrix
        #calib_out['Tr'][:3, :4] = calib_all['Tr'].reshape(3, 4)

        P2 = calib_all['P2'].reshape(3, 4)

        Tr = np.identity(4)
        Tr[:3, :4] = calib_all['Tr'].reshape(3, 4)

        calib_out['P2'] = P2
        calib_out['Tr'] = Tr

        # 🔥 matriz completa LiDAR → imagen
        calib_out['proj'] = P2 @ Tr
        return calib_out

    @staticmethod
    def readPCD(path):
        pcd = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
        return pcd

    @staticmethod
    def readLabel(path):
        label = np.fromfile(path, dtype=np.int32)
        sem_label = label & 0xFFFF  # semantic label in lower half
        inst_label = label >> 16  # instance id in upper half
        return sem_label, inst_label

    def parsePathInfoByIndex(self, index):
        path = self.pointcloud_files[index]
        # linux path
        if "\\" in path:
            # windows path
            path_split = path.split("\\")
        else:
            path_split = path.split("/")
        seq_id = path_split[-3]
        frame_id = path_split[-1].split(".")[0]
        return seq_id, frame_id

    @staticmethod
    def read_poses(pose_path):
        poses = {}
        with open(pose_path, "r") as pose_file:
            for frame_id, line in enumerate(pose_file):
                values = [float(value) for value in line.strip().split()]
                if len(values) != 12:
                    continue
                pose = np.asarray(values, dtype=np.float32).reshape(3, 4)
                poses[frame_id] = pose[:, 3]
        return poses

    def getPose(self, seq_id, frame_id):
        seq_id = "{0:02d}".format(int(seq_id))
        frame_id = int(frame_id)

        if seq_id not in self.poses:
            return np.zeros(3, dtype=np.float32)

        return self.poses[seq_id].get(
            frame_id,
            np.zeros(3, dtype=np.float32),
        )

    def labelMapping(self, label):
        label = self.class_map_lut[label]
        return label

    def loadLabelByIndex(self, index):
        sem_label, inst_label = self.readLabel(self.label_files[index])

        pcd = self.readPCD(self.pointcloud_files[index])
        seq, _ = self.parsePathInfoByIndex(index)

        sem_label_valid, _ = self.get_valid_labels(sem_label, seq, pcd)
        
        return sem_label_valid, inst_label

    def loadDataByIndex(self, index):
        pointcloud = self.readPCD(self.pointcloud_files[index])
        if self.has_label:
            sem_label, inst_label = self.readLabel(self.label_files[index])
        else:
            # return fake label
            sem_label = np.zeros(pointcloud.shape[0], dtype=np.int32)
            inst_label = np.zeros(pointcloud.shape[0], dtype=np.int32)
        return pointcloud, sem_label, inst_label

    def loadImage(self, index):
        return Image.open(self.image_files[index])

    def mapLidar2Camera(self, seq, pointcloud, img_h, img_w):

        if not self.has_image:
            raise ValueError("cannot mapping pointcloud with has_image=False")

        proj_matrx = self.proj_matrix[seq]

        # only keep point in front of the vehicle
        keep_mask = pointcloud[:, 0] > 0.5
        pointcloud_xyz = pointcloud[keep_mask][:, :3]  # solo X,Y,Z
        pointcloud_hcoord = np.concatenate([pointcloud_xyz, np.ones(
            [keep_mask.sum(), 1], dtype=np.float32)], axis=1)
        mapped_points = (proj_matrx @ pointcloud_hcoord.T).T  # n, 3
        # scale 2D points
        mapped_points = mapped_points[:, :2] / \
                        np.expand_dims(mapped_points[:, 2], axis=1)  # n, 2
        keep_idx_pts = (mapped_points[:, 0] > 0) * (mapped_points[:, 0] < img_h) * (
                mapped_points[:, 1] > 0) * (mapped_points[:, 1] < img_w)
        keep_mask[keep_mask] = keep_idx_pts
        # fliplr so that indexing is row, col and not col, row
        mapped_points = np.fliplr(mapped_points)
        return mapped_points[keep_idx_pts], keep_mask
    
    def mapLidar2CameraCropYaw(self, seq, pointcloud):
        # map lidar to camera view and crop the image by yaw angle
        if not self.has_image:
            raise ValueError("cannot mappint pointcloud with has_image=False")
        
        # only keep point in front of the vehicle
        # only keep the points outside 0.5 meters
        depth = np.linalg.norm(pointcloud[:, :3], 2, axis=1)
        depth_keep_mask = depth > 0.5

        # only keep the points within [fov_left, fov_right] in yaw
        crop_pointcloud = pointcloud.copy()
        yaw = -np.arctan2(crop_pointcloud[:, 1], crop_pointcloud[:, 0])
        fov_keep_mask = (yaw >= self.fov_left) * (yaw <= self.fov_right)
        keep_mask = np.logical_and(depth_keep_mask, fov_keep_mask)
        crop_pointcloud = crop_pointcloud[keep_mask]

        proj_matrx = self.proj_matrix[seq]
        
        pointcloud_hcoord = np.concatenate([crop_pointcloud[:, :3], np.ones(
            [keep_mask.sum(), 1], dtype=np.float32)], axis=1)
        mapped_points = (proj_matrx @ pointcloud_hcoord.T).T  # n, 3
        # scale 2D points
        mapped_points = mapped_points[:, :2] / \
                        np.expand_dims(mapped_points[:, 2], axis=1)  # n, 2
        # fliplr so that indexing is row, col and not col, row
        mapped_points = np.fliplr(mapped_points)

        return crop_pointcloud, mapped_points, keep_mask

    def get_valid_labels(self, sem_label, seq, pointcloud, img_h=375, img_w=1242):
        """
        Returns semantic labels filtered by the same projection mask
        used for camera mapping (equivalent to valid_mask).
        """
        _, keep_mask = self.mapLidar2Camera(seq, pointcloud, img_h, img_w)
        sem_label_valid = sem_label[keep_mask]
        return sem_label_valid, keep_mask    

    def get_valid_crop_region(self, pixels, img_shape, margin=5):

        h, w = img_shape[:2]
        pixels = pixels.astype(np.int32)

        mask = (
            (pixels[:, 0] >= 0) & (pixels[:, 0] < h) &
            (pixels[:, 1] >= 0) & (pixels[:, 1] < w)
        )

        pixels_valid = pixels[mask]

        if len(pixels_valid) == 0:
            return 0, w, 0, h

        u_min = np.min(pixels_valid[:, 1])
        u_max = np.max(pixels_valid[:, 1])

        v_min = np.min(pixels_valid[:, 0])
        v_max = np.max(pixels_valid[:, 0])

        u_min = max(0, u_min - margin)
        v_min = max(0, v_min - margin)

        u_max = min(w, u_max + margin)
        v_max = min(h, v_max + margin)

        return u_min, u_max, v_min, v_max

    def crop_image_and_pixels(self, img, pixels, u_min, u_max, v_min, v_max):

        # recortar imagen
        cropped_img = img[v_min:v_max, u_min:u_max]

        # máscara de puntos dentro del ROI
        keep_mask = (
            (pixels[:, 0] >= v_min) & (pixels[:, 0] < v_max) &
            (pixels[:, 1] >= u_min) & (pixels[:, 1] < u_max)
        )

        keep_idx = np.where(keep_mask)[0]

        pixels_crop = pixels[keep_idx].copy()

        # ajustar coordenadas
        pixels_crop[:, 0] -= v_min
        pixels_crop[:, 1] -= u_min

        return cropped_img, pixels_crop, keep_idx    
    
    def resize_fixed_height(self, img, pixels, target_h=256):

        h, w = img.shape[:2]

        # 🔹 factor de escala
        scale = target_h / h

        new_w = int(w * scale)

        img_resized = np.array(
            Image.fromarray(img).resize((new_w, target_h))
        )

        # 🔹 escalar píxeles
        pixels_scaled = pixels.copy().astype(np.float32)
        pixels_scaled[:, 0] *= scale
        pixels_scaled[:, 1] *= scale

        return img_resized, pixels_scaled.astype(np.int32), scale

    def resize_to_fixed_size(self, img, pixels, target_w=1194, target_h=242):

        h, w = img.shape[:2]

        scale = min(target_w / w, target_h / h)

        new_w = int(w * scale)
        new_h = int(h * scale)

        img_resized = np.array(
            Image.fromarray(img).resize((new_w, new_h))
        )

        # escalar píxeles
        pixels_scaled = pixels.astype(np.float32).copy()
        pixels_scaled[:, 0] *= scale
        pixels_scaled[:, 1] *= scale

        # padding
        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)

        x_offset = (target_w - new_w) // 2
        y_offset = (target_h - new_h) // 2

        canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = img_resized

        pixels_scaled[:, 0] += y_offset
        pixels_scaled[:, 1] += x_offset

        # redondeo
        pixels_scaled = np.round(pixels_scaled).astype(np.int32)

        # 🔥 FILTRO FINAL (MUY IMPORTANTE)
        keep_mask = (
            (pixels_scaled[:, 0] >= 0) & (pixels_scaled[:, 0] < target_h) &
            (pixels_scaled[:, 1] >= 0) & (pixels_scaled[:, 1] < target_w)
        )

        keep_idx = np.where(keep_mask)[0]

        pixels_final = pixels_scaled[keep_idx]

        return canvas, pixels_final, keep_idx

    def draw_projection(self, img, pixels, depths, step=2, alpha=0.8):

        # 🔹 submuestreo (evita saturación)
        pixels = pixels.astype(np.int32)
        pixels = pixels[::step]
        depths = depths[::step]

        # 🔹 normalizar profundidad
        d_min, d_max = depths.min(), depths.max()
        depths_norm = (depths - d_min) / (d_max - d_min + 1e-6)

        # 🔹 colormap
        cmap = plt.get_cmap("turbo")
        colors = (cmap(depths_norm)[:, :3] * 255).astype(np.uint8)

        overlay = img.copy()
        h, w, _ = img.shape

        # =============================
        # 🔥 DIBUJO SUAVE (DISCO)
        # =============================
        for (v, u), c, d in zip(pixels, colors, depths_norm):

            # 🔥 grosor adaptativo (cerca más grande)
            radius = int(1 + 2 * (1 - d))   # rango [1,3]

            for du in range(-radius, radius + 1):
                for dv in range(-radius, radius + 1):

                    if du*du + dv*dv > radius*radius:
                        continue  # 🔥 forma circular

                    uu = u + du
                    vv = v + dv

                    if 0 <= uu < w and 0 <= vv < h:
                        overlay[vv, uu] = c

        # 🔹 mezcla (blending)
        img_out = (alpha * overlay + (1 - alpha) * img).astype(np.uint8)

        return img_out    

    def __len__(self):
        return len(self.pointcloud_files)
    
class SemanticKittiRGB(SemanticKitti):
    def __init__(self, root,
                 sequences,
                 config_path,
                 has_image=True,
                 has_pcd=True,
                 has_label=True):
        self.root = root
        self.sequences = sequences
        self.sequences.sort()
        self.has_label = has_label
        self.has_image = has_image
        self.has_pcd = has_pcd

        # check file exists
        if os.path.isfile(config_path):
            self.data_config = yaml.safe_load(open(config_path, "r"))
        else:
            raise ValueError("config file not found: {}".format(config_path))

        if os.path.isdir(self.root):
            print("Dataset found: {}".format(self.root))
        else:
            raise ValueError("dataset not found: {}".format(self.root))

        self.pointcloud_files = []
        self.label_files = []
        self.image_files = []
        self.proj_matrix = {}

        for seq in self.sequences:
            seq = "{0:02d}".format(int(seq))
            print("parsing SemanticKittiRGB seq {}...".format(seq))

            # get file list from path
            pointcloud_path = os.path.join(self.root, seq, "eight_channel_data")
            pointcloud_files = [os.path.join(pointcloud_path, f) for f in os.listdir(
                pointcloud_path) if ".bin" in f]

            label_path = os.path.join(self.root, seq, "labels")
            label_files = [os.path.join(label_path, f)
                           for f in os.listdir(label_path) if ".label" in f]

            image_path = os.path.join(self.root, seq, "image_2")
            image_files = [os.path.join(image_path, f) for f in os.listdir(
                image_path) if ".png" in f]

            if self.has_pcd:
                if self.has_label:
                    assert (len(pointcloud_files) == len(label_files))
                if self.has_image:
                    assert (len(pointcloud_files) == len(image_files))

            self.pointcloud_files.extend(pointcloud_files)
            self.label_files.extend(label_files)
            self.image_files.extend(image_files)

            if self.has_image:
                calib_path = os.path.join(self.root, seq, "calib.txt")
                calib = self.read_calib(calib_path)
                proj_matrix = np.matmul(calib["P2"], calib["Tr"])
                self.proj_matrix[seq] = proj_matrix

        if self.has_pcd:
            self.pointcloud_files.sort()
        if self.has_label:
            self.label_files.sort()
        if self.has_image:
            self.image_files.sort()
        print("Using {} SemanticKittiRGB pointclouds from sequences {}".format(
            len(self.pointcloud_files), self.sequences))

        sem_color_map = self.data_config["color_map"]
        max_sem_key = 0
        for k, v in sem_color_map.items():
            if k + 1 > max_sem_key:
                max_sem_key = k + 1
        self.sem_color_lut = np.zeros((max_sem_key + 100, 3), dtype=np.float32)
        for k, v in sem_color_map.items():
            self.sem_color_lut[k] = np.array(v, np.float32) / 255.0

        sem_color_inv_map = self.data_config["color_map_inv"]
        max_sem_key = 0
        for k, v in sem_color_inv_map.items():
            if k + 1 > max_sem_key:
                max_sem_key = k + 1
        self.sem_color_lut_inv = np.zeros((max_sem_key + 100, 3), dtype=np.float32)
        for k, v in sem_color_inv_map.items():
            self.sem_color_lut_inv[k] = np.array(v, np.float32) / 255.0

        self.inst_color_map = np.random.uniform(
            low=0.0, high=1.0, size=(10000, 3))

        learning_map = self.data_config["learning_map"]
        max_key = 0
        for k, v in learning_map.items():
            if k > max_key:
                max_key = k

        self.class_map_lut = np.zeros((max_key + 100), dtype=np.int32)
        for k, v in learning_map.items():
            self.class_map_lut[k] = v

        learning_map = self.data_config["learning_map_inv"]
        max_key = 0
        for k, v in learning_map.items():
            if k > max_key:
                max_key = k

        self.class_map_lut_inv = np.zeros((max_key + 100), dtype=np.int32)
        for k, v in learning_map.items():
            self.class_map_lut_inv[k] = v


        cls_content = self.data_config["content"]
        content = np.zeros(len(self.data_config["learning_map_inv"]), dtype=np.float32)
        for cl, freq in cls_content.items():
            x_cl = self.class_map_lut[cl]
            content[x_cl] += freq
        self.cls_freq = content

        self.mapped_cls_name = self.data_config["mapped_class_name"]

    @staticmethod
    def readPCD(path):
        pcd = np.fromfile(path, dtype=np.float32).reshape(-1, 8)
        return pcd
