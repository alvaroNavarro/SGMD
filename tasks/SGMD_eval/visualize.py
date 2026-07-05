import argparse
try:
    from .option import OptionVisualize
except ImportError:
    from option import OptionVisualize
import os
import yaml
import torch
import numpy as np
import pc_processor
from pc_processor import common
import cv2
from tqdm import tqdm
from glob import glob

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
os.environ["QT_OPENGL"] = "software"

# ====================================
# Auxiliary functions for visualizer
# ====================================
def is_label(filename): return filename.endswith('.label')
def is_img(filename): return filename.endswith('.png')

def load_lidar_points(lidar_path):
    points = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 4)
    return points[:, :4]  # x, y, z, intensity

def blend_circle(img, center, radius, color, alpha):
    overlay = img.copy()
    cv2.circle(overlay, center, radius, color, -1)
    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0, dst=img)


def project_lidar_to_image(points, labels, img, K, T, color_map, style=None):
    """Proyecta nube de puntos en la imagen RGB"""
    if style is None:
        style = {}
    if points.shape[0] != labels.shape[0]:
        raise ValueError(
            "Point/label length mismatch: "
            f"{points.shape[0]} points vs {labels.shape[0]} labels. "
            "Use the prediction velodyne folder generated together with predictions/*.label."
        )
    background_labels = set(int(x) for x in style.get("background_labels", []))
    background_radius = int(style.get("background_radius", 1))
    background_alpha = float(style.get("background_alpha", 0.22))
    object_radius = int(style.get("object_radius", 2))
    object_alpha = float(style.get("object_alpha", 0.9))
    draw_outline = bool(style.get("draw_outline", True))
    # Transformar LiDAR → cámara
    cam_points = (T @ np.hstack((points[:, :3], np.ones((points.shape[0], 1)))).T).T
    in_front = cam_points[:, 2] > 0
    cam_points, labels = cam_points[in_front], labels[in_front]

    # Proyección 2D
    pixels = (K @ cam_points[:, :3].T).T
    pixels[:, 0] /= pixels[:, 2]
    pixels[:, 1] /= pixels[:, 2]
    finite = np.isfinite(pixels[:, 0]) & np.isfinite(pixels[:, 1])
    finite &= (pixels[:, 0] > np.iinfo(np.int32).min) & (pixels[:, 0] < np.iinfo(np.int32).max)
    finite &= (pixels[:, 1] > np.iinfo(np.int32).min) & (pixels[:, 1] < np.iinfo(np.int32).max)
    pixels, labels = pixels[finite], labels[finite]
    pixels = pixels[:, :2].astype(np.int32)

    # Filtrar puntos dentro de la imagen
    h, w, _ = img.shape
    valid = (pixels[:, 0] >= 0) & (pixels[:, 0] < w) & (pixels[:, 1] >= 0) & (pixels[:, 1] < h)
    pixels, labels = pixels[valid], labels[valid]

    # Colorear puntos según la etiqueta
    # SemanticKITTI stores colors as BGR in the 0-255 range; img is RGB here.
    colors = np.array([color_map.get(int(l), [0, 0, 0]) for l in labels], dtype=np.float32)
    if colors.size and colors.max() <= 1.0:
        colors *= 255.0
    colors = colors[:, ::-1].astype(np.uint8)

    # Dibujar puntos directamente en la imagen (más rápido que plt)
    for pass_is_background in (True, False):
        for (u, v, c, label) in zip(pixels[:, 0], pixels[:, 1], colors, labels):
            is_background = int(label) in background_labels
            if is_background != pass_is_background:
                continue
            radius = background_radius if is_background else object_radius
            alpha = background_alpha if is_background else object_alpha
            center = (int(u), int(v))
            if draw_outline and not is_background and radius > 1:
                blend_circle(img, center, radius + 1, [0, 0, 0], min(0.75, alpha))
            blend_circle(img, center, radius, c.tolist(), alpha)

    return img    

def read_calib_file(filepath):
    """Read calib.txt y return the dictionary"""
    data = {}
    with open(filepath, 'r') as f:
        for line in f.readlines():
            if ':' not in line:
                continue
            key, value = line.split(':', 1)
            data[key] = np.array([float(x) for x in value.strip().split()])
    return data


def get_matrices(calib_path):
    calib = read_calib_file(calib_path)

    # ===== Intrinsics (K) =====
    # Use P2 (default left camera)
    P2 = calib['P2'].reshape(3, 4)
    K = P2[:, :3]

    # ===== Extrinsics (T) =====
    if 'Tr' in calib:
        Tr = calib['Tr'].reshape(3, 4)
    elif 'Tr_velo_to_cam' in calib:
        Tr = calib['Tr_velo_to_cam'].reshape(3, 4)
    else:
        raise ValueError("The transformation matrix (Tr) is not found in the calibration file.")

    # Convertir a matriz homogénea 4x4
    T = np.eye(4)
    T[:3, :4] = Tr

    return K, T

#============================================================================
# VISUALIZATION PREDICTIONS CLASS
#============================================================================

class VisualizePredictions(object):
    def __init__(self, settings: OptionVisualize):
        self.settings = settings

        self.settings.check_path()
        
        # Print the summary
        print("*" * 80)
        print("Interface: ")
        print("Dataset: ", self.settings.data_root)
        print("Config: ", self.settings.config_path)
        print("Sequence: ", self.settings.seq)
        print("Predictions: ", self.settings.prediction_path)
        print("Ignore semantic: ", self.settings.ignore_semantics)
        print("Ignore safety: ", self.settings.ignore_safety)
        print("Offset: ", self.settings.offset)
        print("Max images: ", self.settings.max_images)
        print("Visualization style: ", self.settings.visual_style)
        print("*" * 80)

        if self.settings.prediction_path:
            prediction_scan_paths = os.path.join(self.settings.prediction_path, "velodyne")
        else:
            prediction_scan_paths = None

        if prediction_scan_paths and os.path.isdir(prediction_scan_paths):
            scan_paths = prediction_scan_paths
            print("Prediction velodyne folder exists! Using valid projected points from %s" % scan_paths)
        else:
            scan_paths = os.path.join(self.settings.data_root, self.settings.seq, "velodyne")

        if os.path.isdir(scan_paths):
            print("Sequence folder exists! Using sequence from %s" % scan_paths)
        else:
            raise  OSError("Sequence folder doesn't exist! Exiting...")
            
        # populate the pointclouds
        scan_names = [os.path.join(dp, f) for dp, dn, fn in os.walk(
            os.path.expanduser(scan_paths)) for f in fn]
        scan_names.sort()

        img_paths = os.path.join(self.settings.data_root, self.settings.seq, "image_2")

        if os.path.isdir(img_paths):
            print("Image folder exists! Using images from %s" % img_paths)
        else:
            print("Image folder doesn't exist! Exiting...")
            quit()

        img_names = [os.path.join(dp, f) for dp, dn, fn in os.walk(
            os.path.expanduser(img_paths)) for f in fn if is_img(f)]
        img_names.sort()    

        if not self.settings.ignore_semantics:
            if self.settings.prediction_path:
                label_paths = os.path.join(self.settings.prediction_path, "predictions")
            else:    
                label_paths= os.path.join(self.settings.data_root, self.settings.seq, "labels")
            if os.path.isdir(label_paths):
                print("Labels folder exists! Using labels from %s" % label_paths)
            else:
                raise  OSError("Labels folder doesn't exist! Exiting...")
            
            label_names = [os.path.join(dp, f) for dp, dn, fn in os.walk(
                os.path.expanduser(label_paths)) for f in fn]
            label_names.sort()

            if not self.settings.ignore_safety:
                assert (len(label_names) == len(scan_names))

        # Create a folder where the projected visualization images are saved.
        projection_path = self.settings.visualization_path
        os.makedirs(projection_path, exist_ok=True)       

        if self.settings.ignore_semantics:
             scan = common.LaserScan(project=True)  # project all opened scans to spheric proj
        else:
            semantic_kitti_file = os.path.abspath(os.path.join(
                os.path.dirname(__file__),
                '..',
                '..',
                'pc_processor',
                'dataset',
                'semantic_kitti',
                'semantic-kitti.yaml',
            ))
            semantic_kitti_yaml = yaml.safe_load(open(semantic_kitti_file, "r"))
            color_dict = semantic_kitti_yaml["color_map"]
            scan = common.SemLaserScan(color_dict, project=True)

        #======================================================
        # VISUALIZATION
        #======================================================
        calib_file = os.path.join(self.settings.data_root, self.settings.seq, "calib.txt")    
        K, T = get_matrices(calib_file)

        print('Saving projected images...')   
        saved_images = 0

        for i, (lidar_name, img_name, label_name) in enumerate(
            tqdm(zip(scan_names, img_names, label_names), total=max(1, len(scan_names)//self.settings.every_n))):

            if saved_images >= self.settings.max_images:
                break

            if i % self.settings.every_n != 0:  # Skip intermediate frames to speed up visualization
                continue

            labels = np.fromfile(label_name, dtype=np.int32) & 0xFFFF
            points = load_lidar_points(lidar_name)
            img = cv2.imread(img_name)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            projected_img = project_lidar_to_image(
                points,
                labels,
                img,
                K,
                T,
                color_dict,
                style=self.settings.visual_style,
            )

            # Guardar resultado
            out_path = os.path.join(projection_path, f"{i:06d}_proj.png")
            cv2.imwrite(out_path, cv2.cvtColor(projected_img, cv2.COLOR_RGB2BGR))
            saved_images += 1
            
        print('Visualization completed! %d projected images saved to %s' % (saved_images, projection_path))

        #------------------------------------------------------
        # create a visualizer
        semantics = not self.settings.ignore_semantics
        if not semantics:
            label_names = None
        self.vis = common.LaserScanVis(scan=scan,
                        scan_names=scan_names,
                        label_names=label_names,
                        offset=self.settings.offset,
                        semantics=semantics,
                        instances=False)      

    def run(self):
        pass
        #self.vis.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize Options")
    parser.add_argument("config_path", type=str, metavar="config_path",
                        help="path of config file, type: string")
    parser.add_argument("--id", type=int, metavar="experiment_id", required=False,
                        help="id of experiment", default=0)
    args = parser.parse_args()
    vis = VisualizePredictions(OptionVisualize(args.config_path))
    print("===init env success===")
    vis.run()
