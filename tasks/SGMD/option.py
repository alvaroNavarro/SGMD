import os
import yaml
import time

import pc_processor


class Option(object):
    def __init__(self, config_path):
        self.config_path = config_path
        self.config = yaml.safe_load(open(config_path, "r"))

        # ---------------------------- general options -----------------
        self.save_path = self.config["save_path"]  # log path
        self.seed = self.config["seed"]  # manually set RNG seed
        self.gpu = self.config["gpu"]  # GPU id to use, e.g. "0,1,2,3"
        self.rank = 0  # rank of distributed thread
        self.world_size = 1  #
        self.distributed = False  #
        self.n_gpus = len(self.gpu.split(","))  # # number of GPUs to use by default
        self.dist_backend = "nccl"
        self.dist_url = "env://"

        self.print_frequency = self.config["print_frequency"]  # print frequency (default: 10)
        self.n_threads = self.config["n_threads"]  # number of threads used for data loading
        self.experiment_id = self.config["experiment_id"]  # identifier for experiment

        output_config = self.config.get("output", {})
        self.save_checkpoints = bool(
            output_config.get("save_checkpoints", True)
        )
        self.save_training_images = bool(
            output_config.get("save_training_images", False)
        )
        self.training_image_phases = {
            int(phase)
            for phase in output_config.get(
                "training_image_phases", [1, 2, 3]
            )
        }
        self.training_image_every_n_epochs = max(
            1,
            int(output_config.get("training_image_every_n_epochs", 2)),
        )
        self.training_image_max_batches_per_epoch = max(
            1,
            int(
                output_config.get(
                    "training_image_max_batches_per_epoch", 1
                )
            ),
        )
        self.save_tensorboard = bool(
            output_config.get("save_tensorboard", True)
        )
        self.save_tensorboard_images = (
            self.save_tensorboard
            and bool(output_config.get("save_tensorboard_images", False))
        )
        self.save_batch_features = bool(
            output_config.get(
                "save_batch_features",
                self.config.get("save_data", False),
            )
        )
        # Backward-compatible alias used by legacy snapshot code.
        self.save_data = self.save_batch_features
        self.resume_in_place = bool(
            output_config.get("resume_in_place", True)
        )

        # --------------------------- data config ------------------------
        self.dataset = self.config["dataset"]
        self.nclasses = self.config["nclasses"]
        self.data_root = self._resolve_path(self.config["data_root"])
        self.has_label = self.config["has_label"]

        # --------------- train config ------------------------
        self.n_epochs = self.config["n_epochs"]  # number of total epochs
        self.phase_schedule = pc_processor.utils.validate_phase_schedule(
            self.config.get(
                "phase_schedule",
                pc_processor.utils.DEFAULT_PHASE_SCHEDULE,
            ),
            self.n_epochs,
        )
        self.batch_size = self.config["batch_size"]  # mini-batch size
        self.lidar_lr = self.config["lidar_lr"]     # initial learning rate for LiDAR + RGB module
        self.refine_lr = self.config["refine_lr"]   # Initial learning rate for Refinement module
        self.descriptor_lr = self.config["descriptor_lr"]
        self.aux_lr = self.config["aux_lr"]
        self.warmup_epochs = self.config["warmup_epochs"]
        self.momentum = self.config["momentum"]
        self.weight_decay = self.config["weight_decay"]
        self.val_only = self.config["val_only"]
        self.is_debug = self.config["is_debug"]
        self.val_frequency = self.config["val_frequency"]
        self.deterministic = self.config.get("deterministic", False)
        self.print_model_summary = self.config.get(
            "print_model_summary",
            True,
        )
        stop_after_phase = os.environ.get(
            "SGMD_STOP_AFTER_PHASE",
            self.config.get("stop_after_phase"),
        )
        self.stop_after_phase = (
            int(stop_after_phase)
            if stop_after_phase is not None
            else None
        )
        if (
            self.stop_after_phase is not None
            and self.stop_after_phase not in {1, 2, 3, 4, 5}
        ):
            raise ValueError("stop_after_phase must be between 1 and 5")

        # --------------------------- model options -----------------------
        self.net_type = self.config["net_type"]
        self.lambda_ = self.config["lambda"]
        self.lambda_contrastive = self.config["lambda_contrastive"]
        self.gamma = self.config["gamma"]
        self.tau = self.config["tau"]
        
        self.img_backbone = self.config["img_backbone"]
        self.base_channels = self.config["base_channels"]
        self.imagenet_pretrained = self.config["imagenet_pretrained"]
        self.fusion_module = self.config.get("fusion_module", "ffam_pp")
        self.descriptor_hidden_dim = int(
            self.config.get("descriptor_hidden_dim", 128)
        )
        self.descriptor_dim = int(self.config.get("descriptor_dim", 256))
        self.contrastive_temperature = float(
            self.config.get("contrastive_temperature", 0.07)
        )
        descriptor_config = self.config.get("descriptor", {})
        self.descriptor_loss_variant = descriptor_config.get(
            "loss_variant",
            "spatial_multi_positive_infonce_memory_bank",
        )
        self.semantic_alignment_weight = float(
            descriptor_config.get("semantic_alignment_weight", 0.1)
        )
        self.spatial_positive_distance = float(
            descriptor_config.get("spatial_positive_distance", 5.0)
        )
        self.spatial_negative_exclusion_distance = float(
            descriptor_config.get(
                "spatial_negative_exclusion_distance",
                10.0,
            )
        )
        self.spatial_hard_negative_distance = float(
            descriptor_config.get("spatial_hard_negative_distance", 20.0)
        )
        self.spatial_hard_negative_topk = int(
            descriptor_config.get("spatial_hard_negative_topk", 0)
        )
        self.spatial_hard_negative_weight = float(
            descriptor_config.get("spatial_hard_negative_weight", 1.0)
        )
        self.spatial_temporal_window = int(
            descriptor_config.get("spatial_temporal_window", 50)
        )
        self.descriptor_memory_size = int(
            descriptor_config.get("descriptor_memory_size", 4096)
        )
        self.descriptor_memory_reset_phases = {
            int(phase)
            for phase in descriptor_config.get(
                "reset_memory_on_phase_start",
                [],
            )
        }
        self.cls_freq = self.config["cls_freq"]
        self.train_sequences = [
            int(sequence)
            for sequence in self.config.get(
                "train_sequences",
                [0, 1, 2, 3, 4, 5, 6, 7, 9, 10],
            )
        ]
        self.validation_sequences = [
            int(sequence)
            for sequence in self.config.get("validation_sequences", [8])
        ]

        # --------------------------- checkpoint model ----------------------
        checkpoint_value = os.environ.get(
            "SGMD_RESUME_CHECKPOINT",
            self.config.get("checkpoint"),
        )
        self.checkpoint = self._resolve_path(checkpoint_value)
        self.pretrained_model = self._resolve_path(
            self.config.get("pretrained_model")
        )
        self.dataset_config_path = self._resolve_path(
            self.config.get(
                "dataset_config_path",
                "../../pc_processor/dataset/semantic_kitti/semantic-kitti.yaml",
            )
        )

        self._prepare()

    def phase_for_epoch(self, epoch):
        return pc_processor.utils.phase_for_epoch(epoch, self.phase_schedule)

    def activate_phase(self, phase_info):
        self.active_phase = int(phase_info["phase"])
        phase_name = pc_processor.utils.phase_directory_name(phase_info)
        self.phase_path = os.path.join(self.phases_path, phase_name)
        self.batch_logs_path = os.path.join(self.phase_path, "features")
        self.images_path = os.path.join(self.phase_path, "images")
        return self.phase_path

    def should_save_training_image_sample(self, phase, epoch, batch_idx):
        return (
            self.save_training_images
            and int(phase) in self.training_image_phases
            and int(epoch) % self.training_image_every_n_epochs == 0
            and int(batch_idx) < self.training_image_max_batches_per_epoch
        )

    def _resolve_path(self, value):
        if value is None:
            return None
        value = os.path.expanduser(os.path.expandvars(value))
        if "$" in value:
            raise ValueError("Unresolved environment variable in path: {}".format(value))
        if not os.path.isabs(value):
            value = os.path.join(os.path.dirname(self.config_path), value)
        return os.path.abspath(value)

    def _prepare(self):
        batch_size = self.batch_size * self.n_gpus
        output_root = self._resolve_path(self.save_path)
        if self.checkpoint is not None and not os.path.isfile(
            self.checkpoint
        ):
            raise FileNotFoundError(
                "Resume checkpoint not found: {}".format(self.checkpoint)
            )
        self.resume_existing_run = bool(
            self.checkpoint is not None and self.resume_in_place
        )

        if self.resume_existing_run:
            self.save_path = (
                pc_processor.utils.infer_run_path_from_checkpoint(
                    self.checkpoint
                )
            )
        else:
            run_name = "sgmd_{}_{}_{}_e{}-bs{}-lr{}_{}".format(
                self.dataset.lower(),
                self.fusion_module,
                self.img_backbone,
                self.n_epochs,
                batch_size,
                self.lidar_lr,
                time.strftime("%Y-%m-%d_%H_%M_%S", time.localtime()),
            )
            self.save_path = os.path.join(output_root, run_name)

        self.phases_path = os.path.join(self.save_path, "phases")
        self.phase_path = None
        self.active_phase = None
        self.batch_logs_path = None
        self.images_path = None

    def check_path(self):
        if pc_processor.utils.is_main_process():
            if os.path.exists(self.save_path):
                if not self.resume_existing_run:
                    raise FileExistsError(
                        "Run directory already exists: {}".format(
                            self.save_path
                        )
                    )
            else:
                os.makedirs(self.save_path)
            os.makedirs(self.phases_path, exist_ok=True)
