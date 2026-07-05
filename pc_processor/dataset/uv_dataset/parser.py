import csv
import math
import os

import numpy as np
import yaml
from PIL import Image

from pc_processor.dataset.semantic_kitti.parser import SemanticKitti


def _numeric_stem(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    return int(stem) if stem.isdigit() else stem


class UVDataset(SemanticKitti):
    """UV LiDAR-camera sequence exposed through the SemanticKITTI interface."""

    def __init__(
        self,
        root,
        config_path,
        camera_dir="image_00",
        intrinsic_path=None,
        extrinsic_path=None,
        image_offset=1,
        intensity_scale=255.0,
        sequence_id=None,
    ):
        self.root = os.path.abspath(root)
        self.has_label = False
        self.has_image = True
        self.has_pcd = True
        self.image_offset = int(image_offset)
        self.intensity_scale = float(intensity_scale)
        self.sequence_id = sequence_id or os.path.basename(self.root.rstrip("\\/"))

        if not os.path.isdir(self.root):
            raise ValueError("dataset not found: {}".format(self.root))
        if not os.path.isfile(config_path):
            raise ValueError("config file not found: {}".format(config_path))

        pointcloud_dir = os.path.join(self.root, "velodyne_points", "data")
        image_dir = os.path.join(self.root, camera_dir, "data")
        self.pointcloud_files = sorted(
            [
                os.path.join(pointcloud_dir, name)
                for name in os.listdir(pointcloud_dir)
                if name.lower().endswith(".pcd")
            ],
            key=_numeric_stem,
        )
        all_images = sorted(
            [
                os.path.join(image_dir, name)
                for name in os.listdir(image_dir)
                if name.lower().endswith((".png", ".jpg", ".jpeg"))
            ],
            key=_numeric_stem,
        )

        usable = min(len(self.pointcloud_files), len(all_images) - self.image_offset)
        if usable <= 0:
            raise ValueError("no synchronized UV LiDAR-camera pairs found")
        self.pointcloud_files = self.pointcloud_files[:usable]
        self.image_files = all_images[self.image_offset:self.image_offset + usable]
        self.label_files = []

        intrinsic_path = intrinsic_path or os.path.join(
            self.root, "calibration", "intrinsics", "front_camera.yaml"
        )
        extrinsic_path = extrinsic_path or os.path.join(
            self.root, "calibration", "extrinsics", "front_camera_lidar.csv"
        )
        self._load_calibration(intrinsic_path, extrinsic_path)
        self._load_semantic_metadata(config_path)

        print(
            "Using {} synchronized UV pointcloud-image pairs from {}".format(
                len(self.pointcloud_files), self.sequence_id
            )
        )

    def _load_calibration(self, intrinsic_path, extrinsic_path):
        with open(intrinsic_path, "r") as stream:
            intrinsic = yaml.safe_load(stream)
        values = intrinsic["camera_matrix"]["data"]
        self.camera_matrix = np.asarray(values, dtype=np.float64).reshape(3, 3)
        distortion = intrinsic.get("distortion_coefficients", {}).get(
            "data", [0.0] * 5
        )
        self.distortion = np.asarray(distortion, dtype=np.float64)

        with open(extrinsic_path, "r", newline="") as stream:
            row = next(csv.DictReader(stream))
        roll = float(row["roll"])
        pitch = float(row["pitch"])
        yaw = float(row["yaw"])
        self.camera_to_lidar_rotation = (
            self._rotation_z(yaw)
            @ self._rotation_y(pitch)
            @ self._rotation_x(roll)
        )
        self.camera_to_lidar_translation = np.asarray(
            [float(row["x"]), float(row["y"]), float(row["z"])],
            dtype=np.float64,
        )

    def _load_semantic_metadata(self, config_path):
        with open(config_path, "r") as stream:
            self.data_config = yaml.safe_load(stream)

        learning_map = self.data_config["learning_map"]
        self.class_map_lut = np.zeros(max(learning_map) + 100, dtype=np.int32)
        for source, target in learning_map.items():
            self.class_map_lut[source] = target

        learning_map_inv = self.data_config["learning_map_inv"]
        self.class_map_lut_inv = np.zeros(
            max(learning_map_inv) + 100, dtype=np.int32
        )
        for source, target in learning_map_inv.items():
            self.class_map_lut_inv[source] = target

        self.mapped_cls_name = self.data_config["mapped_class_name"]

    @staticmethod
    def _rotation_x(angle):
        c, s = math.cos(angle), math.sin(angle)
        return np.asarray([[1, 0, 0], [0, c, -s], [0, s, c]])

    @staticmethod
    def _rotation_y(angle):
        c, s = math.cos(angle), math.sin(angle)
        return np.asarray([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    @staticmethod
    def _rotation_z(angle):
        c, s = math.cos(angle), math.sin(angle)
        return np.asarray([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    @staticmethod
    def readPCD(path):
        with open(path, "r") as stream:
            while True:
                line = stream.readline()
                if not line:
                    raise ValueError("invalid PCD header: {}".format(path))
                if line.strip().lower() == "data ascii":
                    break
            values = np.loadtxt(stream, dtype=np.float32, usecols=(0, 1, 2, 3))

        if values.ndim == 1:
            values = values.reshape(1, -1)
        return values[np.isfinite(values).all(axis=1)]

    def loadDataByIndex(self, index):
        pointcloud = self.readPCD(self.pointcloud_files[index])
        if self.intensity_scale > 0:
            pointcloud[:, 3] = np.clip(
                pointcloud[:, 3] / self.intensity_scale, 0.0, 1.0
            )
        labels = np.zeros(pointcloud.shape[0], dtype=np.int32)
        instances = np.zeros(pointcloud.shape[0], dtype=np.int32)
        return pointcloud, labels, instances

    def loadImage(self, index):
        return Image.open(self.image_files[index]).convert("RGB")

    def parsePathInfoByIndex(self, index):
        frame_id = os.path.splitext(
            os.path.basename(self.pointcloud_files[index])
        )[0]
        return self.sequence_id, frame_id

    def mapLidar2Camera(self, seq, pointcloud, img_w, img_h):
        del seq
        points = np.asarray(pointcloud, dtype=np.float64)
        keep_mask = np.zeros(points.shape[0], dtype=bool)

        # The CSV stores the camera pose in the LiDAR frame, so invert it.
        camera_points = (
            points - self.camera_to_lidar_translation
        ) @ self.camera_to_lidar_rotation
        in_front = camera_points[:, 2] > 0.2
        camera_points = camera_points[in_front]

        x = camera_points[:, 0] / camera_points[:, 2]
        y = camera_points[:, 1] / camera_points[:, 2]
        k1, k2, p1, p2, k3 = np.pad(
            self.distortion[:5], (0, max(0, 5 - len(self.distortion[:5])))
        )
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        x_distorted = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        y_distorted = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y

        fx, fy = self.camera_matrix[0, 0], self.camera_matrix[1, 1]
        cx, cy = self.camera_matrix[0, 2], self.camera_matrix[1, 2]
        u = fx * x_distorted + cx
        v = fy * y_distorted + cy
        valid = (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h)

        front_indices = np.flatnonzero(in_front)
        keep_mask[front_indices[valid]] = True
        pixels = np.stack((v[valid], u[valid]), axis=1)
        return pixels, keep_mask

    def loadLabelByIndex(self, index):
        pointcloud = self.readPCD(self.pointcloud_files[index])
        labels = np.zeros(pointcloud.shape[0], dtype=np.int32)
        return labels, labels

