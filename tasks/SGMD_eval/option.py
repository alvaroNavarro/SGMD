import os 
import yaml
import sys 
import shutil

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

import pc_processor

class Option(object):
    def __init__(self, config_path):
        self.config_path = config_path
        self.config = yaml.safe_load(open(config_path, "r"))

        # ---------------------------- general options -----------------
        self.pretrained_path = self._resolve_path(
            self.config.get("pretrained_path")
        )
        self.save_path = self._resolve_path(
            self.config["output_path"]
        )
        self.seed = self.config["seed"] # manually set RNG seed
        self.gpu = self.config["gpu"] # GPU id to use, e.g. "0,1,2,3"
        self.rank = 0 # rank of distributed thread
        self.world_size = 1 # 
        self.distributed = False # 
        self.n_gpus = len(self.gpu.split(",")) # # number of GPUs to use by default
        self.dist_backend = "nccl"
        self.dist_url = "env://"

        self.print_frequency = self.config["print_frequency"]  # print frequency (default: 10)
        self.n_threads = self.config["n_threads"] # number of threads used for data loading
        self.experiment_id = self.config["experiment_id"] # identifier for experiment
        self.is_debug = self.config["is_debug"]
       
        # --------------------------- data config ------------------------
        self.dataset = self.config["dataset"]        
        self.n_classes = self.config["nclasses"]
        self.data_root = self._resolve_path(self.config["data_root"])
        self.has_label = self.config["has_label"]
        self.sequence = int(self.config.get("sequence", 8))
        self.dataset_config_path = self._resolve_path(
            self.config.get(
                "dataset_config_path",
                "../../pc_processor/dataset/semantic_kitti/semantic-kitti.yaml",
            )
        )
        self.device = self.config.get("device", "cuda")

        # --------------------------- model options -----------------------
        self.net_type = self.config["net_type"]
        self.base_channels = self.config["base_channels"]
        self.img_backbone = self.config["img_backbone"]
        self.imagenet_pretrained = self.config["imagenet_pretrained"]
        self.fusion_module = self.config.get("fusion_module", "ffam_pp")
        self.descriptor_hidden_dim = int(
            self.config.get("descriptor_hidden_dim", 128)
        )
        self.descriptor_output_dim = int(
            self.config.get("descriptor_output_dim", 256)
        )

        # --------------------------- checkpoit model ----------------------
        output_config = self.config.get("output", {})
        self.save_predictions = bool(
            output_config.get(
                "save_predictions",
                self.config.get("save_preds", True),
            )
        )
        self.save_pointcloud_copies = bool(
            output_config.get("save_pointcloud_copies", False)
        )
        # Backward-compatible alias for older evaluation code.
        self.save_preds = self.save_predictions
        checkpoint = self.config.get("checkpoint")
        if checkpoint is not None:
            self.pretrained_model = self._resolve_path(checkpoint)
        elif self.pretrained_path is not None:
            self.pretrained_model = os.path.join(
                self.pretrained_path, "checkpoint", self.config["best_model"]
            )
        else:
            raise ValueError("Either checkpoint or pretrained_path is required")

        self._prepare()

    def _resolve_path(self, value):
        if value is None:
            return None
        value = os.path.expanduser(os.path.expandvars(value))
        if "$" in value:
            raise ValueError(
                "Unresolved environment variable in path: {}".format(value)
            )
        if not os.path.isabs(value):
            value = os.path.join(os.path.dirname(self.config_path), value)
        return os.path.abspath(value)

    def _prepare(self):
        # ---- check params
        # --------------------------------
        
        if not os.path.isfile(self.pretrained_model):
            raise ValueError(
                "Checkpoint not found: {}".format(self.pretrained_model)
            )
        
        if self.config["post"]["KNN"]["use"]:
            knn_str = "KNN-{}".format(self.config["post"]["KNN"]["params"]["search"])
        else:
            knn_str = "noKNN"
        self.save_path = os.path.join(
            self.save_path,
            self.dataset.lower(),
            "sequence_{:02d}".format(self.sequence),
        )

    def check_path(self): 
        if pc_processor.utils.is_main_process():
            os.makedirs(self.save_path, exist_ok=True)


class OptionVisualize(object):
    def __init__(self, config_path):
        
        self.config_path = config_path
        self.config = yaml.safe_load(open(config_path, "r"))

        self.save_path = self._resolve_path(self.config["pretrained_path"])
        self.data_root = self._resolve_path(self.config["data_root"])
        self.experiment_id = self.config["experiment_id"]        # identifier for experiment
        self.enable = self.config["enable"]                      # True to visualize
        self.seq = self.config["seq"]                            # Sequence to visualize
        self.ignore_semantics = self.config["ignore_semantics"]  # Plot the label if the semantic is considered
        self.ignore_safety = self.config["ignore_safety"]
        self.offset = self.config["offset"]                      # Offset to plot
        self.every_n = self.config["every_n"]                    # Slot to save the result
        self.max_images = self.config.get("max_images", 20)       # Maximum projected images to save
        self.out_dir = self._resolve_path(self.config["out_dir"])
        self.visual_style = self.config.get("visual_style", {})

        self._prepare()

    def _resolve_path(self, value):
        value = os.path.expanduser(os.path.expandvars(value))
        if "$" in value:
            raise ValueError(
                "Unresolved environment variable in path: {}".format(value)
            )
        if not os.path.isabs(value):
            value = os.path.join(os.path.dirname(self.config_path), value)
        return os.path.abspath(value)

    def _prepare(self):
        # ---- check params
        # --------------------------------
        
        if not os.path.isdir(self.save_path):
            raise ValueError("pretrained model is required, please train your model first. Path not exist: {}".format(self.save_path))
        
        self.visualization_path = os.path.join(self.out_dir, self.seq)
        self.prediction_path = os.path.join(self.save_path, "preds", "sequences", self.seq)
        #self.prediction_path = None

    def check_path(self): 
        if pc_processor.utils.is_main_process():
            if not os.path.isdir(self.visualization_path):
                os.makedirs(self.visualization_path)
