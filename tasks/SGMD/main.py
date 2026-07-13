import argparse
import datetime
try:
    from .option import Option
    from .trainer import Trainer
except ImportError:
    from option import Option
    from trainer import Trainer
import os
import torch
import json
import random
import numpy as np
import pc_processor
import time

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def atomic_torch_save(state, path, previous_path=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary_path = path + ".tmp"
    try:
        torch.save(state, temporary_path)
        if previous_path is not None and os.path.isfile(path):
            if os.path.isfile(previous_path):
                os.remove(previous_path)
            os.replace(path, previous_path)
        os.replace(temporary_path, path)
    finally:
        if os.path.isfile(temporary_path):
            os.remove(temporary_path)


class Experiment(object):
    def __init__(self, settings: Option):
        self.settings = settings

        os.environ["CUDA_VISIBLE_DEVICES"] = self.settings.gpu
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device != "cuda":
            raise RuntimeError(
                "SGMD training requires a CUDA-capable device and TorchSparse."
            )

        self.settings.check_path()
        # set random seed
        random.seed(self.settings.seed)
        np.random.seed(self.settings.seed)
        torch.manual_seed(self.settings.seed)
        torch.cuda.manual_seed_all(self.settings.seed)
        torch.cuda.set_device(0)
        torch.backends.cudnn.benchmark = not self.settings.deterministic
        torch.backends.cudnn.deterministic = self.settings.deterministic
        if self.settings.deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)

        # init checkpoint
        if not self.settings.distributed or (self.settings.rank == 0):
            self.recorder = pc_processor.checkpoint.Recorder(
                self.settings,
                self.settings.save_path,
                use_tensorboard=self.settings.save_tensorboard,
            )
            print('Recorder is setup')
        else:
            self.recorder = None
            print('No recorder file')

        self.epoch_start = 0
        self.resume_phase = None
        self.resume_best_val_result = None

        # init model
        self.model = self._initModel()

        # init trainer
        self.trainer = Trainer(self.settings, self.model, self.recorder)

        print('Using {} device'.format(device))
        print(torch.cuda.get_device_name(0))

        # load checkpoint
        print('Loading checkpoint..')
        self._loadCheckpoint()


    def _initModel(self):
        if self.settings.net_type in ("MMPSS", "SGMD"):
           model = pc_processor.models.MultiModalPerceptionNet(        
                pcd_channels=5,
                img_channels=3,
                nclasses=self.settings.nclasses,
                base_channels=self.settings.base_channels,
                image_backbone=self.settings.img_backbone,
                imagenet_pretrained=self.settings.imagenet_pretrained,
                fusion_module=self.settings.fusion_module
        )
        else:
            raise ValueError("invalid model: {}".format(
                self.settings.net_type))
        return model

    @staticmethod
    def _read_checkpoint(path):
        try:
            return torch.load(
                path,
                map_location="cpu",
                weights_only=True,
            )
        except TypeError:
            return torch.load(path, map_location="cpu")

    def _loadCheckpoint(self):
        assert self.settings.pretrained_model is None or self.settings.checkpoint is None, "cannot use pretrained weight and checkpoint at the same time"
        if self.settings.pretrained_model is not None:
            if not os.path.isfile(self.settings.pretrained_model):
                raise FileNotFoundError("pretrained model not found: {}".format(self.settings.pretrained_model))
            state_dict = torch.load(self.settings.pretrained_model)
            self.model.load_state_dict(state_dict)
            if self.recorder is not None:
                self.recorder.logger.info("loading pretrained weight from: {}".format(self.settings.pretrained_model))

        if self.settings.checkpoint is not None:
            if not os.path.isfile(self.settings.checkpoint):
                raise FileNotFoundError("checkpoint file not found: {}".format(self.settings.checkpoint))
            loaded_checkpoint_path = self.settings.checkpoint
            try:
                checkpoint_data = self._read_checkpoint(
                    self.settings.checkpoint
                )
            except Exception:
                previous_path = os.path.join(
                    os.path.dirname(self.settings.checkpoint),
                    "checkpoint_previous.pth",
                )
                if (
                    os.path.basename(self.settings.checkpoint)
                    != "checkpoint_latest.pth"
                    or not os.path.isfile(previous_path)
                ):
                    raise
                if self.recorder is not None:
                    self.recorder.logger.warning(
                        "latest checkpoint could not be read; "
                        "falling back to {}".format(previous_path)
                    )
                checkpoint_data = self._read_checkpoint(previous_path)
                loaded_checkpoint_path = previous_path
            self.model.load_state_dict(checkpoint_data["model"])
            if "refine_module" in checkpoint_data:
                self.trainer.refine_module.load_state_dict(
                    checkpoint_data["refine_module"]
                )
            if "descriptor_head" in checkpoint_data:
                self.trainer.descriptor_head.load_state_dict(
                    checkpoint_data["descriptor_head"]
                )
            self.trainer.descriptor_memory_bank = checkpoint_data.get(
                "descriptor_memory_bank"
            )
            self.trainer.descriptor_memory_metadata = checkpoint_data.get(
                "descriptor_memory_metadata"
            )
            optimizer_map = {
                "optimizer": self.trainer.optimizer,
                "aux_optimizer": self.trainer.aux_optimizer,
                "refine_optimizer": self.trainer.refine_optimizer,
                "descriptor_optimizer": self.trainer.descriptor_optimizer,
            }
            for key, optimizer in optimizer_map.items():
                if optimizer is not None and checkpoint_data.get(key) is not None:
                    optimizer.load_state_dict(checkpoint_data[key])
            self.epoch_start = checkpoint_data["epoch"] + 1
            self.resume_phase = checkpoint_data.get("phase")
            self.resume_best_val_result = checkpoint_data.get(
                "best_val_result"
            )
            if self.recorder is not None:
                self.recorder.logger.info(
                    "resuming from epoch {} using {}".format(
                        self.epoch_start,
                        loaded_checkpoint_path,
                    )
                )

    def _checkpoint_state(self, epoch, phase, best_val_result=None):
        return {
            "schema_version": 1,
            "model": self.model.state_dict(),
            "refine_module": self.trainer.refine_module.state_dict(),
            "descriptor_head": self.trainer.descriptor_head.state_dict(),
            "descriptor_memory_bank": self.trainer.descriptor_memory_bank,
            "descriptor_memory_metadata": (
                self.trainer.descriptor_memory_metadata
            ),
            "optimizer": self.trainer.optimizer.state_dict(),
            "aux_optimizer": (
                self.trainer.aux_optimizer.state_dict()
                if self.trainer.aux_optimizer is not None else None
            ),
            "refine_optimizer": self.trainer.refine_optimizer.state_dict(),
            "descriptor_optimizer": self.trainer.descriptor_optimizer.state_dict(),
            "epoch": epoch,
            "phase": phase,
            "best_val_result": best_val_result,
            "phase_schedule": self.settings.phase_schedule,
            "fusion_module": self.settings.fusion_module,
            "seed": self.settings.seed,
            "run_path": self.settings.save_path,
            "phase_path": self.settings.phase_path,
            "config": self.settings.config,
        }

    def _activate_phase(self, phase_info):
        phase_path = self.settings.activate_phase(phase_info)
        if self.recorder is not None:
            self.recorder.activate_phase(phase_path)
            self.recorder.logger.info(
                "active output phase: {}".format(phase_path)
            )

    def run(self):
        t_start = time.time()
        if self.settings.val_only:
            epoch = min(self.epoch_start, self.settings.n_epochs - 1)
            self._activate_phase(self.settings.phase_for_epoch(epoch))
            self.trainer.run(epoch, mode="Validation")
            return
        
        best_val_result = None
        active_phase = None
        
        for epoch in range(self.epoch_start, self.settings.n_epochs):
            phase_info = self.settings.phase_for_epoch(epoch)
            if phase_info["phase"] != active_phase:
                active_phase = phase_info["phase"]
                resuming_same_phase = (
                    active_phase == self.resume_phase
                )
                if (
                    active_phase
                    in self.settings.descriptor_memory_reset_phases
                    and not resuming_same_phase
                ):
                    self.trainer.descriptor_memory_bank = None
                    self.trainer.descriptor_memory_metadata = None
                    if self.recorder is not None:
                        self.recorder.logger.info(
                            "reset descriptor memory at phase {} boundary"
                            .format(active_phase)
                        )
                self._activate_phase(phase_info)
                if (
                    active_phase == self.resume_phase
                    and self.resume_best_val_result is not None
                ):
                    best_val_result = self.resume_best_val_result
                else:
                    best_val_result = None

            val_result = self.trainer.run(epoch, mode="Train")       

            phase_ends_here = (
                epoch + 1 == int(phase_info["end_epoch"])
            )
            if (
                epoch % self.settings.val_frequency == 0
                or epoch == self.settings.n_epochs - 1
                or phase_ends_here
            ):
                val_result = self.trainer.run(epoch, mode="Validation")              
                metrics_path = os.path.join(
                    self.settings.phase_path, "validation_metrics.jsonl"
                )
                with open(metrics_path, "a", encoding="utf-8") as metrics_file:
                    metrics_file.write(json.dumps({
                        **val_result,
                        "fusion_module": self.settings.fusion_module,
                        "seed": self.settings.seed,
                    }) + "\n")

                # save best result
                if (
                    self.recorder is not None
                    and self.settings.save_checkpoints
                ):

                    state = self._checkpoint_state(
                        epoch,
                        val_result["phase"],
                        best_val_result,
                    )

                    if val_result["phase"] == 4:

                        saved_path = os.path.join(
                            self.recorder.checkpoint_path,
                            "phase4_descriptor_checkpoint.pth"
                        )

                        atomic_torch_save(state, saved_path)

                    else:
                        metric_keys = ["Acc", "IOU", "Recall"]

                        if best_val_result is None:
                            best_val_result = {
                                k: -float("inf") for k in metric_keys
                            }

                        for k in metric_keys:

                            v = val_result[k]

                            if v >= best_val_result[k]:

                                self.recorder.logger.info(
                                    "get better {} model: {}".format(k, v)
                                )

                                saved_path = os.path.join(
                                    self.recorder.checkpoint_path,
                                    "best_{}_model.pth".format(k)
                                )

                                best_val_result[k] = v

                                state["best_val_result"] = best_val_result
                                atomic_torch_save(state, saved_path)

            # save checkpoint
            if (
                self.recorder is not None
                and self.settings.save_checkpoints
            ):
                saved_path = os.path.join(
                    self.recorder.checkpoint_path,
                    "checkpoint_latest.pth",
                )
                previous_path = os.path.join(
                    self.recorder.checkpoint_path,
                    "checkpoint_previous.pth",
                )
                checkpoint_data = self._checkpoint_state(
                    epoch,
                    val_result["phase"],
                    best_val_result,
                )
                atomic_torch_save(
                    checkpoint_data,
                    saved_path,
                    previous_path=previous_path,
                )

                 # log
                if val_result["phase"] != 4:
                    if best_val_result is not None:
                        log_str = ">>> Best Result: "
                        for k, v in best_val_result.items():
                            log_str += "{}: {} ".format(k, v)
                        self.recorder.logger.info(log_str)

            if (
                phase_ends_here
                and self.settings.stop_after_phase == active_phase
            ):
                if self.recorder is not None:
                    self.recorder.logger.info(
                        "Stopping cleanly after phase {} at epoch {}. "
                        "Resume from checkpoint_latest.pth to continue."
                        .format(active_phase, epoch)
                    )
                break
        cost_time = time.time() - t_start
        if self.recorder is not None:
            self.recorder.logger.info("==== total cost time: {}".format(
                datetime.timedelta(seconds=cost_time)))
            self.recorder.tensorboard.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Experiment Options")
    parser.add_argument("config_path", type=str, metavar="config_path",
                        help="path of config file, type: string")
    parser.add_argument("--id", type=int, metavar="experiment_id", required=False,
                        help="id of experiment", default=0)
    args = parser.parse_args()
    exp = Experiment(Option(args.config_path))
    print("===init env success===")
    exp.run()
