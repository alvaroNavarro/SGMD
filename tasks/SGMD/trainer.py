import numpy as np
import torch
import torch.nn as nn
import time
try:
    from .option import Option
except ImportError:
    from option import Option
import torch.nn as nn
import datetime
import pc_processor
import math
import yaml
import csv
from torchsparse.utils.quantize import sparse_quantize
from torchsparse.utils.collate import sparse_collate
from torchsparse import SparseTensor

from torchinfo import summary

import torch.nn.functional as F
from pc_processor.PointRefine.spvcnn import SPVCNN
from pc_processor.descriptor.semantic_learning_descriptor import SemanticGuidedDescriptorHead
from pc_processor.loss.contrastive_loss import FullContrastiveLoss

import os
import cv2
import matplotlib.pyplot as plt

from torch.utils.data._utils.collate import default_collate

device = torch.device("cuda")

def custom_collate(batch):
    input_feature = torch.stack([item[0] for item in batch])
    input_mask    = torch.stack([item[1] for item in batch])
    input_label   = torch.stack([item[2] for item in batch])

    mapped_pointcloud = [item[3] for item in batch]   # 🔥 lista
    keep_pointcloud   = [item[4] for item in batch]
    unproj_labels     = [item[5] for item in batch]
    n_points          = [item[6] for item in batch]

    extra_param = [item[7] for item in batch]  # No hacer torch.stack

    return (input_feature, input_mask, input_label,
            mapped_pointcloud, keep_pointcloud,
            unproj_labels, n_points, extra_param)

class Trainer(object):
    def __init__(self, settings: Option, model: nn.Module, recorder=None):
        # init params
        self.settings = settings
        self.recorder = recorder
        self.model = model.cuda()
        self.remain_time = pc_processor.utils.RemainTime(
            self.settings.n_epochs)

        self.print_model_only_once = False    

        # init data loader
        self.train_loader, self.val_loader, self.train_set, self.val_set = self._initDataloader()

        self.refine_module = SPVCNN(num_classes=self.settings.nclasses,
                                    cr=1.0,
                                    pres=0.05,
                                    vres=0.05)
        self.refine_module.to(device)

        self.descriptor_head = SemanticGuidedDescriptorHead(
            in_channels=self.settings.nclasses,      # ajustar según lidar_last_feature channels
            hidden_dim=self.settings.descriptor_hidden_dim,
            embed_dim=self.settings.descriptor_dim,
            semantic_dim=self.settings.nclasses
        ).cuda()

        self.contrastive_loss = FullContrastiveLoss(
            temperature=self.settings.contrastive_temperature,
            alpha=self.settings.semantic_alignment_weight,
            spatial_positive_distance=self.settings.spatial_positive_distance,
            spatial_negative_exclusion_distance=(
                self.settings.spatial_negative_exclusion_distance
            ),
            spatial_hard_negative_distance=(
                self.settings.spatial_hard_negative_distance
            ),
            spatial_hard_negative_topk=(
                self.settings.spatial_hard_negative_topk
            ),
            spatial_hard_negative_weight=(
                self.settings.spatial_hard_negative_weight
            ),
            spatial_temporal_window=self.settings.spatial_temporal_window,
        ).cuda()
        self.descriptor_memory_bank = None
        self.descriptor_memory_metadata = None
        self.descriptor_memory_size = self.settings.descriptor_memory_size

        # init criterion
        self.criterion = self._initCriterion()
        
        # init optimizer
        [self.optimizer, self.aux_optimizer, self.refine_optimizer, self.descriptor_optimizer] = self._initOptimizer()

        # get metrics for pcd
        self.metrics_fusion = pc_processor.metrics.IOUEval(
            n_classes=self.settings.nclasses, device=torch.device("cpu"),
            ignore=self.ignore_class, is_distributed=self.settings.distributed)
        self.metrics_fusion.reset()

        # get metrics for pcd refine
        self.metrics_refine = pc_processor.metrics.IOUEval(
            n_classes=self.settings.nclasses, device=torch.device("cpu"),
            ignore=self.ignore_class, is_distributed=self.settings.distributed)
        self.metrics_refine.reset()

        # get metrics for img
        self.metrics_img = pc_processor.metrics.IOUEval(
            n_classes=self.settings.nclasses, device=torch.device("cpu"),
            ignore=self.ignore_class, is_distributed=self.settings.distributed)
        self.metrics_img.reset()

        # get metrics for descriptor
        self.metric_descriptor = pc_processor.metrics.DescriptorEval(
            device=torch.device("cpu"),
            recall_ks=[1,5,10],
            spatial_positive_distance=self.settings.spatial_positive_distance,
            spatial_temporal_window=self.settings.spatial_temporal_window,
        )
        self.metric_descriptor.reset()

        print('Learning Rate LiDAR + RGB:       {}'.format(self.settings.lidar_lr))
        print('Learning Rate Refinment:         {}'.format(self.settings.refine_lr))
        print('Learning Rate Descriptor:        {}'.format(self.settings.descriptor_lr))
        print('Learning Rate Aux (RGB Decoder): {}'.format(self.settings.aux_lr))

        self.scheduler = pc_processor.utils.WarmupCosineLR(
            optimizer=self.optimizer,
            lr=self.settings.lidar_lr,
            warmup_steps=self.settings.warmup_epochs * len(self.train_loader),
            momentum=self.settings.momentum,
            max_steps=len(self.train_loader) * (self.settings.n_epochs-self.settings.warmup_epochs))
        
        """
        self.refine_scheduler = pc_processor.utils.WarmupCosineLR(
            optimizer=self.refine_optimizer,
            lr=self.settings.refine_lr,
            warmup_steps=self.settings.warmup_epochs * len(self.train_loader),
            momentum=self.settings.momentum,
            max_steps=len(self.train_loader) * (self.settings.n_epochs - self.settings.warmup_epochs))

        self.descriptor_scheduler = pc_processor.utils.WarmupCosineLR(
            optimizer=self.descriptor_optimizer,
            lr=self.settings.descriptor_lr,
            warmup_steps=self.settings.warmup_epochs * len(self.train_loader),
            momentum=self.settings.momentum,
            max_steps=len(self.train_loader) *
                    (self.settings.n_epochs - self.settings.warmup_epochs))    

        if self.aux_optimizer is not None:
            self.aux_scheduler = pc_processor.utils.WarmupCosineLR(
                optimizer=self.aux_optimizer,
                lr=self.settings.aux_lr,
                warmup_steps=self.settings.warmup_epochs * len(self.train_loader),
                momentum=self.settings.momentum,
                max_steps=len(self.train_loader) * (self.settings.n_epochs-self.settings.warmup_epochs))
        else:
            self.aux_scheduler = None      
        """    
    # ------------------------------------------------------------------
    # functions for initialization
    # ------------------------------------------------------------------
    def _initOptimizer(self):
        
        for p in self.model.camera_stream_encoder.parameters():
            p.requires_grad = False

        adam_opt = torch.optim.AdamW(
            self.model.lidar_encoder.parameters(),
            lr=self.settings.lidar_lr
        )

        refine_optimizer = torch.optim.Adam(
            self.refine_module.parameters(),
            lr=self.settings.refine_lr,
            weight_decay=self.settings.weight_decay 
        )

        descriptor_optimizer = torch.optim.Adam(
            self.descriptor_head.parameters(),
            lr=self.settings.descriptor_lr,
            weight_decay=self.settings.weight_decay
        )

        sgd_opt = torch.optim.SGD(
            self.model.camera_stream_decoder.parameters(),
            lr=self.settings.aux_lr,
            nesterov=True,
            momentum=self.settings.momentum,
            weight_decay=self.settings.weight_decay
        )

        optimizer = [adam_opt, sgd_opt, refine_optimizer, descriptor_optimizer]
        return optimizer

    #---------------------------------------------------------------------------------
    #  Set phases
    #---------------------------------------------------------------------------------
    def set_phase(self, epoch):
        phase = self.settings.phase_for_epoch(epoch)["phase"]

        if phase == 1:
            self._freeze(self.refine_module)
            self._freeze(self.descriptor_head)
            self._unfreeze(self.model.lidar_encoder)
            self._unfreeze(self.model.camera_stream_decoder)

        elif phase == 2:
            self._freeze(self.model.lidar_encoder)
            self._freeze(self.model.camera_stream_decoder)
            self._unfreeze(self.refine_module)
            self._freeze(self.descriptor_head)

        elif phase == 3:
            self._unfreeze(self.model.lidar_encoder)
            self._unfreeze(self.model.camera_stream_decoder)
            self._unfreeze(self.refine_module)
            self._freeze(self.descriptor_head)  

        elif phase == 4:
            self._freeze(self.model.lidar_encoder)
            self._freeze(self.model.camera_stream_decoder)
            self._unfreeze(self.refine_module)
            self._unfreeze(self.descriptor_head)      
            
        elif phase == 5:
            self._unfreeze(self.model.lidar_encoder)
            self._unfreeze(self.model.camera_stream_decoder)
            self._unfreeze(self.refine_module)
            self._unfreeze(self.descriptor_head)
        else:
            raise ValueError("Unsupported training phase: {}".format(phase))

        return phase

    #---------------------------------------------------------------------------------------
    #  Freeze abd unfreeze the respective model
    #---------------------------------------------------------------------------------------
    def _freeze(self, module):
        for p in module.parameters():
            p.requires_grad = False

    def _unfreeze(self, module):
        for p in module.parameters():
            p.requires_grad = True

    #---------------------------------------------------------------------------------------
    #  Init Dataloader
    #---------------------------------------------------------------------------------------
    def _initDataloader(self):
        cls_freq = np.array(self.settings.cls_freq)
        cls_freq = cls_freq / cls_freq.sum()
        cls_freq[0] = 0

        if self.settings.dataset == "SemanticKitti":
            data_config_path = self.settings.dataset_config_path
            trainset = pc_processor.dataset.semantic_kitti.SemanticKitti(
                root=self.settings.data_root,
                sequences=self.settings.train_sequences,
                config_path=data_config_path
            )
            semantic_kitti_yaml = yaml.safe_load(open(data_config_path, "r"))
            self.color_dict = semantic_kitti_yaml["color_map"]
            self.cls_weight = 1 / (cls_freq + 1e-8)
            self.cls_weight[0] = 0
            self.ignore_class = []
            for cl, _ in enumerate(self.cls_weight):
                if trainset.data_config["learning_ignore"][cl]:
                    self.cls_weight[cl] = 0
                if self.cls_weight[cl] < 1e-10:
                    self.ignore_class.append(cl)
            if self.recorder is not None:
                self.recorder.logger.info("weight: {}".format(self.cls_weight))
            self.mapped_cls_name = trainset.mapped_cls_name

            valset = pc_processor.dataset.semantic_kitti.SemanticKitti(
                root=self.settings.data_root,
                sequences=self.settings.validation_sequences,
                config_path=data_config_path
            )
            
        else:
            raise ValueError(
                "invalid dataset: {}".format(self.settings.dataset))

        train_pv_loader = pc_processor.dataset.semanticKITTI_refine_PerspectiveViewLoader(
            dataset=trainset,
            config=self.settings.config,
            is_train=True, pcd_aug=False, img_aug=True, use_padding=True)
        
        val_pv_loader = pc_processor.dataset.semanticKITTI_refine_PerspectiveViewLoader(
            dataset=valset,
            config=self.settings.config,
            is_train=False, use_padding=True)

        train_loader = torch.utils.data.DataLoader(
                train_pv_loader,
                batch_size=self.settings.batch_size[0],
                num_workers=self.settings.n_threads,
                shuffle=True,
                drop_last=True,
                collate_fn=custom_collate
        )

        val_loader = torch.utils.data.DataLoader(
                val_pv_loader,
                batch_size=self.settings.batch_size[1],
                num_workers=self.settings.n_threads,
                shuffle=False,
                drop_last=False,
                collate_fn=custom_collate
        )
        
        return train_loader, val_loader, trainset, valset
            
    #=====================================================================================
    #   CRITERION
    #=====================================================================================
    def _initCriterion(self):
        criterion = {}
        criterion["lovasz"] = pc_processor.loss.Lovasz_softmax(ignore=0)
        criterion["lovasz_point"] = pc_processor.loss.Lovasz_softmax_PointCloud(ignore=0)

        if self.settings.dataset == "SemanticKitti":
            alpha = np.log(1+self.cls_weight)
            alpha = alpha / alpha.max()
            
        alpha[0] = 0

        if self.recorder is not None:
            self.recorder.logger.info("focal_loss alpha: {}".format(alpha))
        criterion["focal_loss"] = pc_processor.loss.FocalSoftmaxLoss(
            self.settings.nclasses, gamma=2, alpha=alpha, softmax=False)
        criterion["focal_loss_point"] = pc_processor.loss.FocalSoftmaxLoss_Point(
            self.settings.nclasses, gamma=2, alpha=alpha, softmax=False,ignore=0)

        # set device
        for _, v in criterion.items():
            v.cuda()
        return criterion

    # -------------------------------------------------------------------------
    # functions for running
    # -------------------------------------------------------------------------

    def _backward(self, loss, phase):
        self.optimizer.zero_grad()

        if phase == 2 or phase == 3:
            self.refine_optimizer.zero_grad()  

        elif phase == 4:
            self.refine_optimizer.zero_grad()
            self.descriptor_optimizer.zero_grad()

        elif phase == 5:
            self.refine_optimizer.zero_grad()    
            self.descriptor_optimizer.zero_grad()  

        if self.aux_optimizer is not None:
            self.aux_optimizer.zero_grad()

        loss.backward()

        #self.optimizer.step()
        #if self.aux_optimizer is not None:   
        #    self.aux_optimizer.step()

    def _computeClassifyLoss(self, pred, label, label_mask):

        mask = label_mask > 0

        loss_foc = self.criterion["focal_loss"](
            pred, label, mask=mask)

        pred_valid = pred.permute(0, 2, 3, 1)[mask]   # (N, C)
        label_valid = label[mask]                     # (N,)    

        if pred_valid.shape[0] == 0:
            loss_lov = torch.tensor(0.0, device=pred.device)
        else:
            loss_lov = self.criterion["lovasz"](
                pred_valid.unsqueeze(0),
                label_valid.unsqueeze(0)
            )

            if not torch.is_tensor(loss_lov):
                loss_lov = torch.tensor(loss_lov, device=pred.device, dtype=torch.float32)
        
        if self.settings.n_gpus > 1 and not self.settings.distributed:
            loss_lov = loss_lov.mean()
            loss_foc = loss_foc.mean()

        return loss_lov, loss_foc

    def _compute_descriptor_pair_by_batch(
        self,
        refined_features,
        semantic_logits,
        xyz,
        batch_ids,
        max_desc_points=8192
    ):
        """Build one global descriptor per sample so InfoNCE has BxB logits."""
        descriptor_i_list = []
        descriptor_j_list = []
        descriptor_batch_ids = []

        semantic_probs = F.softmax(semantic_logits.float(), dim=-1)
        depth = torch.norm(xyz.float(), dim=1, keepdim=True)

        for b in torch.unique(batch_ids).long():
            mask_b = batch_ids == b

            refined_b = refined_features[mask_b]
            semantic_b = semantic_probs[mask_b]
            depth_b = depth[mask_b]

            if refined_b.numel() == 0:
                continue

            refined_i, depth_i, semantic_i = self._sample_descriptor_view(
                refined_b,
                depth_b,
                semantic_b,
                max_desc_points=max_desc_points,
            )
            refined_j, depth_j, semantic_j = self._sample_descriptor_view(
                refined_b,
                depth_b,
                semantic_b,
                max_desc_points=max_desc_points,
            )

            descriptor_i = self.descriptor_head(
                refined_i,
                depth_i,
                semantic_i,
            )

            descriptor_j = self.descriptor_head(
                refined_j,
                depth_j,
                semantic_j,
            )

            descriptor_i_list.append(descriptor_i)
            descriptor_j_list.append(descriptor_j)
            descriptor_batch_ids.append(int(b.item()))

        if len(descriptor_i_list) < 2:
            return None, None, None

        return (
            torch.cat(descriptor_i_list, dim=0),
            torch.cat(descriptor_j_list, dim=0),
            torch.as_tensor(descriptor_batch_ids, dtype=torch.long),
        )

    def _sample_descriptor_view(
        self,
        refined_features,
        depth,
        semantic_probs,
        max_desc_points=8192,
        point_keep_ratio=0.75,
        min_points=128,
        feature_noise_std=0.02,
        depth_noise_std=0.01,
    ):
        num_points = refined_features.shape[0]
        view_points = min(num_points, max_desc_points)

        if num_points > view_points:
            index = torch.randperm(
                num_points,
                device=refined_features.device,
            )[:view_points]
            refined_features = refined_features[index]
            depth = depth[index]
            semantic_probs = semantic_probs[index]

        keep_points = int(view_points * point_keep_ratio)
        keep_points = max(
            1,
            min(view_points, max(min_points, keep_points)),
        )
        if keep_points < view_points:
            index = torch.randperm(
                view_points,
                device=refined_features.device,
            )[:keep_points]
            refined_features = refined_features[index]
            depth = depth[index]
            semantic_probs = semantic_probs[index]

        if feature_noise_std > 0:
            refined_features = (
                refined_features
                + feature_noise_std * torch.randn_like(refined_features)
            )
        if depth_noise_std > 0:
            depth = depth * (
                1.0 + depth_noise_std * torch.randn_like(depth)
            )
            depth = depth.clamp(min=0.0)

        return (
            refined_features.unsqueeze(0),
            depth.unsqueeze(0),
            semantic_probs.unsqueeze(0),
        )

    def _get_descriptor_memory(self, device):
        if (
            self.descriptor_memory_bank is None
            or self.descriptor_memory_bank.numel() == 0
        ):
            return None
        return self.descriptor_memory_bank.to(device)

    def _get_descriptor_memory_metadata(self, device):
        if self.descriptor_memory_metadata is None:
            return None
        return {
            key: value.to(device)
            for key, value in self.descriptor_memory_metadata.items()
        }

    def _build_descriptor_metadata(
        self,
        batch_metadata,
        descriptor_batch_ids,
        device,
    ):
        if batch_metadata is None or descriptor_batch_ids is None:
            return None

        seq_ids = []
        frame_ids = []
        poses = []
        for batch_id in descriptor_batch_ids.tolist():
            metadata = batch_metadata[int(batch_id)]
            seq_ids.append(int(metadata["seq_id"]))
            frame_ids.append(int(metadata["frame_id"]))
            poses.append(metadata["pose"].float())

        return {
            "seq": torch.as_tensor(
                seq_ids,
                dtype=torch.long,
                device=device,
            ),
            "frame": torch.as_tensor(
                frame_ids,
                dtype=torch.long,
                device=device,
            ),
            "pose": torch.stack(poses, dim=0).to(device),
        }

    @staticmethod
    def _concat_descriptor_metadata(first, second):
        if first is None:
            return second
        if second is None:
            return first
        return {
            key: torch.cat([first[key], second[key]], dim=0)
            for key in first
        }

    @staticmethod
    def _duplicate_descriptor_metadata(metadata):
        if metadata is None:
            return None
        return {
            key: torch.cat(
                [value.detach().cpu(), value.detach().cpu()],
                dim=0,
            )
            for key, value in metadata.items()
        }

    def _update_descriptor_memory(
        self,
        descriptor_i,
        descriptor_j,
        metadata=None,
    ):
        if (
            descriptor_i is None
            or descriptor_j is None
            or self.descriptor_memory_size <= 0
        ):
            return

        new_descriptors = torch.cat(
            [descriptor_i.detach(), descriptor_j.detach()],
            dim=0,
        ).float().cpu()
        new_metadata = self._duplicate_descriptor_metadata(metadata)

        if self.descriptor_memory_bank is None:
            self.descriptor_memory_bank = new_descriptors
            self.descriptor_memory_metadata = new_metadata
        else:
            self.descriptor_memory_bank = torch.cat(
                [self.descriptor_memory_bank, new_descriptors],
                dim=0,
            )
            self.descriptor_memory_metadata = (
                self._concat_descriptor_metadata(
                    self.descriptor_memory_metadata,
                    new_metadata,
                )
            )

        self.descriptor_memory_bank = self.descriptor_memory_bank[
            -self.descriptor_memory_size:
        ].contiguous()
        if self.descriptor_memory_metadata is not None:
            for key in self.descriptor_memory_metadata:
                self.descriptor_memory_metadata[key] = (
                    self.descriptor_memory_metadata[key][
                        -self.descriptor_memory_size:
                    ].contiguous()
                )

    def _append_descriptor_metrics_csv(
        self,
        mode,
        epoch,
        refine_lr,
        descriptor_lr,
        loss_refine,
        contrastive_loss,
        mean_acc_pcd,
        mean_iou_pcd,
        metrics
    ):
        batch_logs_path = getattr(self.recorder, "batch_logs_path", None)

        if batch_logs_path is None:
            batch_logs_path = getattr(self.settings, "batch_logs_path", None)

        if batch_logs_path is None:
            batch_logs_path = os.path.join(self.settings.save_path, "features")

        os.makedirs(batch_logs_path, exist_ok=True)

        csv_path = os.path.join(
            batch_logs_path,
            f"descriptor_metrics_{mode}.csv"
        )

        fieldnames = [
            "epoch",
            "mode",
            "refine_lr",
            "descriptor_lr",
            "loss_refine",
            "loss_contrastive",
            "refine_acc",
            "refine_iou",
            "top1",
            "recall_1",
            "recall_5",
            "recall_10",
            "spatial_recall_1",
            "spatial_recall_5",
            "spatial_recall_10",
            "spatial_queries",
            "positive_similarity",
            "negative_similarity",
            "embedding_std",
            "num_descriptors",
            "memory_bank_size",
        ]

        spatial_recall = metrics.get("spatial_recall", {})
        row = {
            "epoch": epoch,
            "mode": mode,
            "refine_lr": float(refine_lr),
            "descriptor_lr": float(descriptor_lr),
            "loss_refine": float(loss_refine),
            "loss_contrastive": float(contrastive_loss),
            "refine_acc": float(mean_acc_pcd),
            "refine_iou": float(mean_iou_pcd),
            "top1": float(metrics["top1"]),
            "recall_1": float(metrics["recall"].get(1, 0.0)),
            "recall_5": float(metrics["recall"].get(5, 0.0)),
            "recall_10": float(metrics["recall"].get(10, 0.0)),
            "spatial_recall_1": float(spatial_recall.get(1, 0.0)),
            "spatial_recall_5": float(spatial_recall.get(5, 0.0)),
            "spatial_recall_10": float(spatial_recall.get(10, 0.0)),
            "spatial_queries": int(metrics.get("spatial_queries", 0)),
            "positive_similarity": float(metrics["positive_similarity"]),
            "negative_similarity": float(metrics["negative_similarity"]),
            "embedding_std": float(metrics["embedding_std"]),
            "num_descriptors": int(metrics.get("num_descriptors", 0)),
            "memory_bank_size": (
                int(self.descriptor_memory_bank.shape[0])
                if self.descriptor_memory_bank is not None
                else 0
            ),
        }

        write_header = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0

        with open(csv_path, "a", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    #----------------------------------------------------------
    # Colorize labels
    #----------------------------------------------------------
    def colorize_labels(self, label, color_map):
        """
        label: (H, W) con valores [0, nclasses-1]
        color_map: dict {class_id: [B, G, R]}
        """
        h, w = label.shape
        color_image = np.zeros((h, w, 3), dtype=np.uint8)

        for k, v in color_map.items():
            mask = label == k
            color_image[mask] = v  # BGR

        # Convertir BGR → RGB
        color_image = color_image[:, :, ::-1]

        return color_image    

    #==============================================================================================
    # VISUALIZE
    #=============================================================================================
    def expand_points(self, image, mask, radius=2):
        """
        Expande puntos válidos usando vecindad circular.

        Args:
            image: (H,W,3)
            mask:  (H,W) bool
            radius: tamaño del punto

        Returns:
            expanded_image
        """

        h, w = mask.shape

        expanded = np.ones_like(image) * 255

        ys, xs = np.where(mask)

        for y, x in zip(ys, xs):

            color = image[y, x]

            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):

                    # forma circular
                    if dy * dy + dx * dx > radius * radius:
                        continue

                    yy = y + dy
                    xx = x + dx

                    if 0 <= yy < h and 0 <= xx < w:
                        expanded[yy, xx] = color

        return expanded

    def visualize_training_sample(self,
                                img, 
                                depth, 
                                pred,
                                mask,
                                gt, 
                                color_map,
                                save_path=None,
                                epoch=0,
                                batch_idx=0,
                                camera_pred=None):

        valid = mask > 0
        depth = depth[0]
        depth_norm = np.zeros_like(depth)

        if np.sum(valid) > 0:
            dmin = depth[valid].min()
            dmax = depth[valid].max()
            depth_norm[valid] = (depth[valid] - dmin) / (dmax - dmin + 1e-6)

        cmap = plt.get_cmap("turbo")
        depth_color = (cmap(depth_norm)[:, :, :3] * 255).astype(np.uint8)

        h, w = depth.shape
        img_depth = np.ones((h, w, 3), dtype=np.uint8) * 255
        
        ys, xs = np.where(valid)

        radius = 2  # 🔥 controla el tamaño (1–3 recomendado)

        for y, x in zip(ys, xs):
            color = depth_color[y, x]

            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):

                    if dy*dy + dx*dx > radius*radius:
                        continue  # forma circular

                    yy = y + dy
                    xx = x + dx

                    if 0 <= yy < h and 0 <= xx < w:
                        img_depth[yy, xx] = color

        # 🔹 GT y PRED
        img_gt_raw   = self.colorize_labels(gt, color_map)
        img_pred_raw = self.colorize_labels(pred, color_map)

        # expandir visualización
        gt_radius = 2
        pred_radius = 2

        img_gt = self.expand_points(
            img_gt_raw,
            valid,
            radius=gt_radius
        )

        img_pred = self.expand_points(
            img_pred_raw,
            valid,
            radius=pred_radius
        )

        if camera_pred is not None:
            # logits/probabilities -> labels
            if isinstance(camera_pred, torch.Tensor):

                # (C,H,W) -> (H,W)
                if camera_pred.ndim == 3:
                    camera_pred = torch.argmax(
                        camera_pred,
                        dim=0
                    )

                # tensor -> numpy
                camera_pred = (
                    camera_pred
                    .detach()
                    .cpu()
                    .numpy()
                )

            # colorize dense prediction
            img_camera_pred = self.colorize_labels(
                camera_pred,
                color_map
            )

        # =============================
        # 🔹 GUARDADO SEPARADO
        # =============================
        if save_path is not None:

            gt_dir   = os.path.join(save_path, "Ground_Truth")
            img_dir  = os.path.join(save_path, "RGB_Image")
            proj_dir = os.path.join(save_path, "LiDAR_Projection")
            pred_dir = os.path.join(save_path, "Fusion_Prediction")
            camera_dir = os.path.join(save_path, "RGB_Prediction")

            os.makedirs(gt_dir,   exist_ok=True)
            os.makedirs(img_dir,  exist_ok=True)
            os.makedirs(proj_dir, exist_ok=True)
            os.makedirs(pred_dir, exist_ok=True)
            os.makedirs(camera_dir, exist_ok=True)

            # --- Image ---
            plt.figure(figsize=(8, 4))
            plt.title("RGB Image", fontsize=14)
            plt.imshow(img)
            plt.axis("off")
            plt.tight_layout()

            plt.savefig(
                os.path.join(img_dir, f"epoch_{epoch}_batch_{batch_idx}.png"),
                bbox_inches='tight',
                dpi=200
            )
            plt.close()

            # -- RGB Prediction ---
            if camera_pred is not None:
                plt.figure(figsize=(12, 6))
                plt.title("RGB Prediction", fontsize=14)
                plt.imshow(img_camera_pred, interpolation='nearest')
                plt.axis("off")
                plt.tight_layout()
                plt.savefig(os.path.join(camera_dir, f"epoch_{epoch}_batch_{batch_idx}.png"), bbox_inches='tight', dpi=200)
                plt.close()

            # --- Ground Truth ---
            plt.figure(figsize=(8, 4))
            plt.title("Ground Truth", fontsize=14)
            plt.imshow(img_gt)
            plt.axis("off")
            plt.tight_layout()
            plt.savefig(os.path.join(gt_dir, f"epoch_{epoch}_batch_{batch_idx}.png"), bbox_inches='tight', dpi=200)
            plt.close()

            # --- Projection ---
            plt.figure(figsize=(8, 4))
            plt.title("LiDAR Projection", fontsize=14)
            plt.imshow(img_depth)
            plt.axis("off")
            plt.tight_layout()
            plt.savefig(os.path.join(proj_dir,  f"epoch_{epoch}_batch_{batch_idx}.png"), bbox_inches='tight', dpi=200)
            plt.close()

            # --- Prediction ---
            plt.figure(figsize=(8, 4))
            plt.title("Fusion Prediction", fontsize=14)
            plt.imshow(img_pred)
            plt.axis("off")
            plt.tight_layout()
            plt.savefig(os.path.join(pred_dir,  f"epoch_{epoch}_batch_{batch_idx}.png"), bbox_inches='tight', dpi=200)
            plt.close()

        else:
            # fallback: mostrar las 3 juntas
            plt.figure(figsize=(20, 15))

            plt.subplot(3, 1, 1)
            plt.title("Ground Truth", fontsize=16)
            plt.imshow(img_gt)
            plt.axis("off")

            plt.subplot(3, 1, 2)
            plt.title("Projection", fontsize=16)
            plt.imshow(img_depth)
            plt.axis("off")

            plt.subplot(3, 1, 3)
            plt.title("Prediction", fontsize=16)
            plt.imshow(img_pred)
            plt.axis("off")

            plt.tight_layout()
            plt.show()   

    def visualize_refine_prediction(
        self,
        refine_logits,
        mapped_pointcloud,
        mask,
        image_shape,
        color_map,
        save_path,
        epoch,
        batch_idx,
        radius=2):

        """
        Visualiza refine logits reproyectados
        sobre range image.

        Args:
            refine_logits: (N,C)
            mapped_pointcloud: (N,2)
            mask: (H,W)
            image_shape: (H,W)
        """

        # =====================================================
        # Prediction
        # =====================================================

        refine_pred = torch.argmax(
            refine_logits,
            dim=1
        )

        refine_pred = (
            refine_pred.detach()
            .cpu()
            .numpy()
        )

        coords = (
            mapped_pointcloud.detach()
            .cpu()
            .numpy()
            .astype(np.int32)
        )

        h, w = image_shape

        # =====================================================
        # Empty prediction map
        # =====================================================

        refine_map = np.zeros(
            (h, w),
            dtype=np.int32
        )

        # =====================================================
        # Reprojection
        # =====================================================

        for idx in range(len(coords)):

            x = coords[idx, 0]
            y = coords[idx, 1]

            if (
                0 <= y < h
                and
                0 <= x < w
            ):

                if mask[y, x] > 0:

                    refine_map[y, x] = (
                        refine_pred[idx]
                    )

        # =====================================================
        # Colorize
        # =====================================================

        refine_color = self.colorize_labels(
            refine_map,
            color_map
        )

        # =====================================================
        # Expand sparse points
        # =====================================================

        refine_color = self.expand_points(
            refine_color,
            mask > 0,
            radius=radius
        )

        # =====================================================
        # Save
        # =====================================================

        refine_dir = os.path.join(save_path, "Refine_Prediction")

        os.makedirs(refine_dir, exist_ok=True)

        plt.figure(figsize=(8, 4))
        plt.title("Refine Prediction", fontsize=14)
        plt.imshow(refine_color)
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(
            os.path.join(
                refine_dir,
                f"epoch_{epoch}_batch_{batch_idx}.png"
            ),
            bbox_inches='tight',
            dpi=200
        )
        plt.close()        

    # ---------------------------------------------------------------------------------------------
    # AUXILIARY FUNCTION TO COMPUTE THE SPARSE INPUTS
    #----------------------------------------------------------------------------------------------
    def build_sparse_inputs(self, lidar_pred, lidar_feat, mapped_pc, keep_pc, labels, n_points):

        all_coords, all_feats, all_labels, all_inverse = [], [], [], []
        all_fusion_preds = []
        all_fusion_logits = []
        all_xyz = []
        base_idx = 0

        B, C, H, W = lidar_feat.shape

        for b in range(B):

            #N = n_points[b]
            N = n_points[b].item() if torch.is_tensor(n_points[b]) else int(n_points[b])

            if N == 0:
                continue

            pc_b = mapped_pc[b]  # [Nmax, 2] o [N, 2]

            px = pc_b[:N, 0].long().clamp(0, H - 1)
            py = pc_b[:N, 1].long().clamp(0, W - 1)        

            #px = mapped_pc[b, :N, 0].long().clamp(0, H-1)
            #py = mapped_pc[b, :N, 1].long().clamp(0, W-1)

            feat_2d = lidar_feat[b]
            feat_pts = feat_2d[:, px, py].permute(1, 0)

            logits_2d = lidar_pred[b]
            fusion_pts = logits_2d[:, px, py].permute(1, 0)

            fusion_pred_pts = fusion_pts.argmax(dim=1)
            fusion_logits_pts = fusion_pts

            # opcional: quitar si quieres probar
            feat_pts = F.normalize(feat_pts, p=2, dim=1)

            xyz = keep_pc[b][:N, :3].to(device)

            voxel_size = 0.06
            coords = torch.floor(xyz / voxel_size).int()
            coords -= coords.min(0, keepdim=True)[0]

            coords_unique, inverse = torch.unique(
                coords, return_inverse=True, dim=0
            )

            inverse = inverse.to(device)

            num_vox = coords_unique.shape[0]

            feats_unique = torch.zeros((num_vox, C), device=feat_pts.device)
            counts = torch.zeros(num_vox, device=feat_pts.device)

            feats_unique.index_add_(0, inverse, feat_pts)
            counts.index_add_(0, inverse, torch.ones_like(feat_pts[:, 0]))

            feats_unique = feats_unique / counts.unsqueeze(1).clamp(min=1)

            ##---------- Temp -----------

            S = fusion_pts.shape[1]

            fusion_logits_unique = torch.zeros(
                (num_vox, S),
                device=fusion_pts.device
            )

            fusion_logits_unique.index_add_(
                0,
                inverse,
                fusion_pts
            )

            fusion_logits_unique = (
                fusion_logits_unique
                / counts.unsqueeze(1).clamp(min=1)
            )

            fusion_pred_unique = fusion_logits_unique.argmax(dim=1)

            # =====================================================
            # VOXEL XYZ
            # =====================================================

            xyz_unique = torch.zeros(
                (num_vox, 3),
                device=xyz.device
            )

            xyz_unique.index_add_(
                0,
                inverse,
                xyz
            )

            xyz_unique = (
                xyz_unique
                / counts.unsqueeze(1).clamp(min=1)
            )

            ##---------------------------

            batch_col = torch.full((num_vox, 1), b, dtype=torch.int, device=coords.device)
            coords_unique = torch.cat([batch_col, coords_unique], dim=1)

            all_coords.append(coords_unique)
            all_feats.append(feats_unique)
            all_labels.append(labels[b][:N].to(device))
            all_inverse.append(inverse + base_idx)

            #all_fusion_preds.append(fusion_pred_pts)
            #all_fusion_logits.append(fusion_logits_pts)

            all_fusion_preds.append(fusion_pred_unique)
            all_fusion_logits.append(fusion_logits_unique)

            all_xyz.append(xyz_unique)

            base_idx += num_vox

        return (
            torch.cat(all_coords),
            torch.cat(all_feats),
            torch.cat(all_labels),
            torch.cat(all_inverse),
            torch.cat(all_fusion_preds).unsqueeze(0),
            torch.cat(all_fusion_logits).unsqueeze(0),
            torch.cat(all_xyz)
        )

    #----------------------------------------------------------------------------------------------
    # ---------------------------------------------------------------------------------------------
    #                           Train or validate the model
    #----------------------------------------------------------------------------------------------
    #----------------------------------------------------------------------------------------------
    def run(self, epoch, mode="Train"):

        phase_info = self.settings.phase_for_epoch(epoch)
        phase = phase_info["phase"]
        
        #----------------------------------------------------
        if mode == "Train":
            dataloader = self.train_loader
            self.model.train()
            self.refine_module.train()
            self.descriptor_head.train()
            
            if self.settings.distributed:
                self.train_sampler.set_epoch(epoch)

        elif mode == "Validation":
            dataloader = self.val_loader
            self.model.eval()
            self.refine_module.eval()
            self.descriptor_head.eval()
        else:
            raise ValueError("invalid mode: {}".format(mode))    

        print(
            "CURRENT EPOCH: {} - PHASE {}: {}".format(
                epoch, phase, phase_info["name"]
            )
        )
        
        lidar_lr = self.optimizer.param_groups[0]["lr"]
        refine_lr = self.refine_optimizer.param_groups[0]["lr"]
        descriptor_lr = self.descriptor_optimizer.param_groups[0]["lr"]

        aux_lr = (
            self.aux_optimizer.param_groups[0]["lr"]
            if self.aux_optimizer is not None else 0
        )

        print(
            f"LR lidar {lidar_lr:.6f} | "
            f"LR refine {refine_lr:.6f} | "
            f"LR desc {descriptor_lr:.6f} | "
            f"LR aux {aux_lr:.6f}"
        )

        self.set_phase(epoch)  # freeze/unfreeze    

        # ======================================================
        # INIT METERS (por fase)
        # ======================================================

        loss_meter = pc_processor.utils.AverageMeter()

        # -------------------------
        # FUSION (2D / range image)
        # -------------------------
        loss_fusion_meter = pc_processor.utils.AverageMeter()
        loss_fusion_lovasz_meter = pc_processor.utils.AverageMeter()
        loss_fusion_focal_meter = pc_processor.utils.AverageMeter()

        # -------------------------
        # REFINEMENT (3D puntos)
        # -------------------------
        loss_refine_meter = pc_processor.utils.AverageMeter()
        loss_refine_lovasz_meter = pc_processor.utils.AverageMeter()
        loss_refine_focal_meter = pc_processor.utils.AverageMeter()
        loss_contrastive_meter = pc_processor.utils.AverageMeter()

        # -------------------------
        # IMAGE (solo si aplica)
        # -------------------------
        loss_img_meter = pc_processor.utils.AverageMeter()
        loss_img_lovasz_meter = pc_processor.utils.AverageMeter()
        loss_img_focal_meter = pc_processor.utils.AverageMeter()

        # ======================================================
        # METRICS
        # ======================================================
        self.metrics_refine.reset()    # refinement
        self.metrics_fusion.reset()    # fusion
        self.metrics_img.reset()       # image
        if phase in (4, 5):
            self.metric_descriptor.reset()

        total_iter = len(dataloader)
        t_start = time.time()

        feature_mean = torch.Tensor(self.settings.config["sensor"]["img_mean"]).unsqueeze(
            0).unsqueeze(2).unsqueeze(2).cuda()
        feature_std = torch.Tensor(self.settings.config["sensor"]["img_stds"]).unsqueeze(
            0).unsqueeze(2).unsqueeze(2).cuda()
        
        print('Model: {}'.format(self.settings.net_type))      

        # Initialize container
        batch_logs = {
            "descriptors": [],
            "refined_features": [],
            "entropy_mean": [],
            "entropy_std": [],
            "img_features": [],
            "decoder_resnet": [],
            "semantic_hist": [],
            "depth_stats": [],
            "cross_modal": []
        }

        epoch_logs = {
            "total_loss": [],
            "loss_refine": [],
            "loss_fusion": [],
            "loss_2d": [],
            "loss_contrastive": []
        }

        descriptors = []
        labels = []
        frame_ids = []

        for batch_idx, (
            input_feature,
            input_mask,
            input_label,
            mapped_pointcloud,
            keep_poincloud,
            unproj_labels,
            n_points,
            batch_metadata,
        ) in enumerate(dataloader):

            if batch_idx==0 and epoch == 0:
                print("warmup_steps:", self.scheduler.warmup_steps)

            if input_feature is None:
                continue

            # ======================================================
            t_process_start = time.time()

            input_feature = input_feature.cuda()
            input_mask = input_mask.cuda()

            input_feature[:, 0:5] = (
                input_feature[:, 0:5] - feature_mean) / feature_std * \
                input_mask.unsqueeze(1).expand_as(input_feature[:, 0:5])
            
            pcd_feature = input_feature[:, 0:5]
            img_feature = input_feature[:, 5:8]

            input_label = input_label.cuda().long()
            label_mask = input_mask

            total_loss = 0

            # ----- Summary Model -----------------------
            if (
                self.settings.print_model_summary
                and self.print_model_only_once is False
            ):
                summary(
                    self.model,
                    input_data=(pcd_feature, img_feature)
                )

                self.print_model_only_once = True

                pytorch_total_params = sum(p.numel() for p in self.model.parameters())
                print('This model has ' + str(pytorch_total_params) + ' parameters to be trained')
            
            # ======================================================
            # forward propergation
            if mode == "Train":

                with torch.amp.autocast(device_type="cuda", enabled=False):
                    lidar_pred, lidar_last_feature, camera_pred, img_features = self.model(pcd_feature, img_feature)                            

                # --- Plot debug -----
                save_image_sample = (
                    self.settings.should_save_training_image_sample(
                        phase,
                        epoch,
                        batch_idx,
                    )
                )
                if save_image_sample:
                    # Predicción
                    preds = torch.argmax(lidar_pred, dim=1)
                    camera_preds = torch.argmax(camera_pred, dim=1)

                    # -----------------------------
                    # Tensores → CPU / numpy
                    # -----------------------------
                    gt = input_label[0].detach().cpu()                     # (H, W) tensor
                    pred = preds[0].detach().cpu().numpy()                 # (H, W) numpy
                    cam_pred = camera_preds[0].detach().cpu().numpy()   # (H, W) numpy

                    # Imagen (C,H,W) → (H,W,C)
                    img = img_feature[0].detach().cpu()
                    img = img.permute(1, 2, 0).numpy()
                    depth = pcd_feature[0].detach().cpu().numpy()            # <- IMPORTANTE: numpy
                    mask = input_mask[0].detach().cpu().numpy()

                    # Visualization--------------------------
                    self.visualize_training_sample(
                        img=img,
                        depth=depth,
                        pred=pred,                        
                        gt=gt,
                        mask=mask,
                        color_map=self.color_dict,
                        save_path=self.settings.images_path,
                        epoch=epoch,
                        batch_idx=batch_idx,
                        camera_pred=cam_pred
                    )

                    print('Images saved in epoch {} batch {}'.format(epoch+1, batch_idx))   
                    #---------------------     

                if phase == 2 or phase == 3:

                    # ======================================================
                    # BACKPROJECTION → VOXELIZATION
                    # ======================================================
                    coords_cat, feats_cat, labels_pts_cat, inverse_cat, fusion_pred_cat, fusion_logits_cat, _ = \
                        self.build_sparse_inputs(lidar_pred,
                                                 lidar_last_feature, 
                                                 mapped_pointcloud, 
                                                 keep_poincloud,
                                                 unproj_labels, n_points
                        )

                    inputs = SparseTensor(coords=coords_cat, feats=feats_cat)       
                    
                    # ======================================================
                    # REFINE MODULE
                    # ======================================================

                    with torch.amp.autocast(device_type="cuda", enabled=False):
                        out = self.refine_module(inputs)   # (M,C)                

                    # --------------------------------------
                    # reconstrucción por punto original
                    # --------------------------------------
                    predict_pts = out[inverse_cat]     # (N_total, C)
                    
                    refine_logits = predict_pts                  # (N,C)
                    fusion_logits = feats_cat                    # ⚠️ importante si usas logits reales mejor

                    labels_pts = labels_pts_cat   

                    semantic_logits = fusion_logits_cat.float()   

                    if save_image_sample:
                        self.visualize_refine_prediction(
                            refine_logits=refine_logits,
                            mapped_pointcloud=mapped_pointcloud[0],
                            mask=mask,
                            image_shape=gt.shape,
                            color_map=self.color_dict,
                            save_path=self.settings.images_path,
                            epoch=epoch,
                            batch_idx=batch_idx,
                            radius=2
                        )              

                if phase in (4, 5):

                    # ======================================================
                    # BACKPROJECTION → VOXELIZATION
                    # ======================================================

                    coords_cat, feats_cat, labels_pts_cat, inverse_cat, fusion_pred_cat, fusion_logits_cat, xyz_cat = \
                        self.build_sparse_inputs(lidar_pred,
                            lidar_last_feature, mapped_pointcloud, keep_poincloud,
                            unproj_labels, n_points
                        )

                    inputs = SparseTensor(coords=coords_cat, feats=feats_cat)       
                    
                    # ======================================================
                    # REFINE MODULE
                    # ======================================================

                    with torch.amp.autocast(device_type="cuda", enabled=False):
                        out = self.refine_module(inputs)   # (M,C)                

                    # --------------------------------------
                    # reconstrucción por punto original
                    # --------------------------------------
                    predict_pts = out[inverse_cat]     # (N_total, C)
                    
                    refine_logits = predict_pts                  # (N,C)
                    fusion_logits = feats_cat                    # ⚠️ importante si usas logits reales mejor

                    labels_pts = labels_pts_cat

                    # =========================================================
                    # BATCHED GLOBAL DESCRIPTORS
                    # =========================================================

                    refined_features = out.float()
                    semantic_logits = fusion_logits_cat.squeeze(0).float()
                    batch_ids = coords_cat[:, 0].long()
                    depth = torch.norm(xyz_cat, dim=1, keepdim=True)

                    (
                        descriptor_i,
                        descriptor_j,
                        descriptor_batch_ids,
                    ) = self._compute_descriptor_pair_by_batch(
                        refined_features=refined_features,
                        semantic_logits=semantic_logits,
                        xyz=xyz_cat,
                        batch_ids=batch_ids
                    )

                    # =========================================================
                    # CONTRASTIVE LOSS
                    # =========================================================

                    descriptor_metadata = None
                    if descriptor_i is not None:
                        descriptor_memory = self._get_descriptor_memory(
                            descriptor_i.device
                        )
                        descriptor_memory_metadata = (
                            self._get_descriptor_memory_metadata(
                                descriptor_i.device
                            )
                        )
                        descriptor_metadata = self._build_descriptor_metadata(
                            batch_metadata,
                            descriptor_batch_ids,
                            descriptor_i.device,
                        )
                        candidate_metadata = (
                            self._concat_descriptor_metadata(
                                descriptor_metadata,
                                descriptor_memory_metadata,
                            )
                        )
                        contrastive_dict = self.contrastive_loss(
                            descriptor_i.float(),
                            descriptor_j.float(),
                            z_memory=descriptor_memory,
                            query_metadata=descriptor_metadata,
                            candidate_metadata=candidate_metadata,
                        )

                        contrastive_loss = contrastive_dict["L_total"]
                        loss_contrastive_meter.update(
                            contrastive_loss.item(),
                            descriptor_i.shape[0],
                        )
                    else:
                        contrastive_dict = {}
                        contrastive_loss = torch.tensor(0.0, device=device)

                # ======================================================
                # COMPUTE LOSSES
                # ======================================================
                loss_refine       = torch.tensor(0.0, device=device)
                loss_cam          = torch.tensor(0.0, device=device)
                loss_fusion       = torch.tensor(0.0, device=device)                                

                if phase == 1:

                    loss_lov_point, loss_foc_point = self._computeClassifyLoss(
                        pred=lidar_pred,
                        label=input_label,
                        label_mask=input_mask
                    )

                    loss_fusion = loss_lov_point + loss_foc_point

                    loss_lov_cam, loss_foc_cam = self._computeClassifyLoss(
                        pred=camera_pred,
                        label=input_label,
                        label_mask=input_mask
                    )

                    loss_cam = loss_lov_cam + loss_foc_cam

                    total_loss = loss_lov_point + loss_foc_point + loss_cam *self.settings.lambda_

                elif phase == 2:

                    predict = predict_pts.unsqueeze(0).permute(0, 2, 1)
                    labels = labels_pts_cat.unsqueeze(0)

                    valid_mask = labels >= 0

                    # 🔹 Lovasz + Focal (refinement)
                    loss_lov_point = self.criterion["lovasz_point"](predict, labels)
                    loss_foc_point = self.criterion["focal_loss_point"](predict, labels, mask=valid_mask)

                    loss_refine = loss_lov_point + 0.1 * loss_foc_point

                    loss_lov_cam, loss_foc_cam = self._computeClassifyLoss(
                        pred=camera_pred,
                        label=input_label,
                        label_mask=input_mask
                    )

                    loss_cam = loss_lov_cam + loss_foc_cam

                    # 🔹 Total
                    total_loss = loss_refine + self.settings.lambda_ * loss_cam

                elif phase == 3:

                    loss_lov_point, loss_foc_point = self._computeClassifyLoss(
                            pred=lidar_pred,
                            label=input_label,
                            label_mask=input_mask
                    )

                    loss_fusion = loss_lov_point + loss_foc_point

                    loss_lov_cam, loss_foc_cam = self._computeClassifyLoss(
                        pred=camera_pred,
                        label=input_label,
                        label_mask=input_mask
                    )

                    loss_cam = loss_lov_cam + loss_foc_cam

                    predict = predict_pts.unsqueeze(0).permute(0, 2, 1)
                    labels = labels_pts_cat.unsqueeze(0)

                    valid_mask = labels >= 0                        

                    # 🔹 Lovasz + Focal (refinement)
                    loss_lov_point = self.criterion["lovasz_point"](predict, labels)
                    loss_foc_point = self.criterion["focal_loss_point"](predict, labels, mask=valid_mask)

                    loss_refine = loss_lov_point + 0.1 * loss_foc_point

                    total_loss = loss_fusion + loss_refine + loss_cam * self.settings.lambda_

                elif phase == 4:

                    predict = predict_pts.unsqueeze(0).permute(0, 2, 1)
                    labels = labels_pts_cat.unsqueeze(0)
                    valid_mask = labels >= 0

                    loss_lov_point = self.criterion["lovasz_point"](predict, labels)
                    loss_foc_point = self.criterion["focal_loss_point"](predict, labels, mask=valid_mask)

                    loss_refine = loss_lov_point + 0.1 * loss_foc_point
                    
                    # =====================================================
                    # REFINEMENT + DESCRIPTOR CONTRASTIVE LOSS
                    # =====================================================

                    total_loss = (
                        loss_refine
                        +
                        self.settings.lambda_contrastive *
                        contrastive_loss
                    )

                else:   

                    # =========================
                    # REFINE LOSS (Lovasz + Focal)
                    # =========================
                    predict = refine_logits.unsqueeze(0).permute(0, 2, 1)
                    labels = labels_pts.unsqueeze(0)

                    valid_mask = labels >= 0

                    loss_lov_point = self.criterion["lovasz_point"](predict, labels)
                    loss_foc_point = self.criterion["focal_loss_point"](predict, labels, mask=valid_mask)

                    loss_refine = loss_lov_point + 0.1 * loss_foc_point

                    # =========================
                    # FUSION LOSS (Lovasz + Focal)
                    # =========================
                    loss_lov_fusion, loss_foc_fusion = self._computeClassifyLoss(
                        pred=lidar_pred,
                        label=input_label,
                        label_mask=input_mask
                    )

                    loss_fusion = loss_lov_fusion + loss_foc_fusion

                    #==========================================================
                    # IMAGE LOSS
                    #==========================================================
                    loss_lov_cam, loss_foc_cam = self._computeClassifyLoss(
                        pred=camera_pred,
                        label=input_label,
                        label_mask=input_mask
                    )

                    loss_cam = loss_lov_cam + loss_foc_cam

                    # =====================================================
                    # CONTRASTIVE LOSS
                    # =====================================================

                    loss_contrastive = contrastive_loss

                    # =========================
                    # TOTAL
                    # =========================
                    total_loss = (
                        loss_fusion
                        + loss_refine
                        + loss_cam *  self.settings.lambda_
                        + self.settings.lambda_contrastive * loss_contrastive
                    ) 

                # ======================================================
                # BACKWARD
                # ======================================================      
                self._backward(total_loss, phase)

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    1.0
                )

                if phase >= 2:
                    torch.nn.utils.clip_grad_norm_(
                        self.refine_module.parameters(),
                        1.0
                    )

                if phase >= 4:
                    torch.nn.utils.clip_grad_norm_(
                        self.descriptor_head.parameters(),
                        1.0
                    )

                if phase == 1:
                    self.optimizer.step()
                    if self.aux_optimizer is not None:
                        self.aux_optimizer.step()

                elif phase == 2:
                    self.refine_optimizer.step()

                elif phase == 3:
                    self.optimizer.step()
                    if self.aux_optimizer is not None:
                        self.aux_optimizer.step()
                    self.refine_optimizer.step()

                elif phase == 4:
                    self.refine_optimizer.step()
                    self.descriptor_optimizer.step()
                    self._update_descriptor_memory(
                        descriptor_i,
                        descriptor_j,
                        descriptor_metadata,
                    )

                elif phase == 5:
                    self.optimizer.step()
                    if self.aux_optimizer is not None:
                        self.aux_optimizer.step()
                    self.refine_optimizer.step()
                    self.descriptor_optimizer.step()
                    self._update_descriptor_memory(
                        descriptor_i,
                        descriptor_j,
                        descriptor_metadata,
                    )

                # ======================================================
                # LOGS
                # ======================================================

                epoch_logs["total_loss"].append(
                    total_loss.item()
                )
                
                if phase == 2 or phase == 3:
                    epoch_logs["loss_refine"].append(
                        loss_refine.item()
                    )

                if phase == 1 or phase == 3:
                    epoch_logs["loss_fusion"].append(
                        loss_fusion.item()
                    )

                if phase == 4:
                    epoch_logs["loss_refine"].append(
                        loss_refine.item()
                    )
                    epoch_logs["loss_contrastive"].append(
                        contrastive_loss.item()
                    )

                if phase == 5:
                    epoch_logs["loss_refine"].append(loss_refine.item())
                    epoch_logs["loss_fusion"].append(loss_fusion.item())
                    epoch_logs["loss_contrastive"].append(
                        contrastive_loss.item()
                    )

                epoch_logs["loss_2d"].append(
                    loss_cam.item()
                )

                # ======================================================
                # SAVE TRAINING SNAPSHOT
                # ======================================================

                if batch_idx % 1000 == 0 and self.settings.save_data:

                    with torch.no_grad():

                        snapshot = {}

                        # ==================================================
                        # TRAINING STATE
                        # ==================================================

                        snapshot["phase"] = phase
                        snapshot["epoch"] = epoch
                        snapshot["batch_idx"] = batch_idx

                        # ==================================================
                        # ENTROPY / UNCERTAINTY
                        # ==================================================

                        probs = lidar_pred

                        entropy = -torch.sum(
                            probs * torch.log(probs + 1e-8),
                            dim=1
                        )

                        snapshot["entropy_mean"] = (
                            entropy.mean().item()
                        )

                        snapshot["entropy_std"] = (
                            entropy.std().item()
                        )

                        # ==================================================
                        # PHASE >= 2
                        # ==================================================

                        if phase >= 2:

                            snapshot["refined_feat_mean"] = (
                                refine_logits.mean().item()
                            )

                            snapshot["refined_feat_std"] = (
                                refine_logits.std().item()
                            )

                        # ==================================================
                        # PHASE >= 3
                        # ==================================================

                        if phase >= 3:

                            # ----------------------------------------------
                            # Semantic histogram
                            # ----------------------------------------------

                            if semantic_logits.dim() == 3:
                                semantic_probs = F.softmax(
                                    semantic_logits,
                                    dim=-1
                                )
                                semantic_hist = torch.mean(
                                    semantic_probs,
                                    dim=1
                                )
                            else:
                                semantic_probs = F.softmax(
                                    semantic_logits,
                                    dim=-1
                                )
                                semantic_hist = torch.mean(
                                    semantic_probs,
                                    dim=0
                                )

                            snapshot["semantic_hist"] = (
                                semantic_hist.detach().cpu()
                            )

                            # ----------------------------------------------
                            # Geometric statistics
                            # ----------------------------------------------

                            snapshot["depth_mean"] = (
                                depth.mean().item()
                            )

                            snapshot["depth_std"] = (
                                depth.std().item()
                            )

                        # ==================================================
                        # PHASE == 4
                        # ==================================================

                        if phase == 4:

                            # ----------------------------------------------
                            # Global descriptor
                            # ----------------------------------------------

                            snapshot["descriptor"] = (
                                descriptor_i.detach().cpu()
                            )

                            # ----------------------------------------------
                            # Descriptor norms
                            # ----------------------------------------------

                            descriptor_norm = torch.norm(
                                descriptor_i,
                                p=2,
                                dim=1
                            )

                            snapshot["descriptor_norm_mean"] = (
                                descriptor_norm.mean().item()
                            )

                            snapshot["descriptor_norm_std"] = (
                                descriptor_norm.std().item()
                            )

                            # ----------------------------------------------
                            # Cross-modal loss
                            # ----------------------------------------------

                            if (
                                isinstance(contrastive_dict, dict)
                                and
                                "L_cross" in contrastive_dict
                            ):

                                snapshot["loss_cross_modal"] = (
                                    contrastive_dict["L_cross"].item()
                                )

                        # ==================================================
                        # SAVE
                        # ==================================================

                        save_name = os.path.join(
                            self.settings.batch_logs_path,
                            f"snapshot_epoch_{epoch}_batch_{batch_idx}.pt"
                        )

                        torch.save(
                            snapshot,
                            save_name
                        )

                        print(
                            f"[INFO] Snapshot saved: {save_name}"
                        )                                               
            
            elif mode == "Validation":
                with torch.no_grad():
                    lidar_pred, lidar_last_feature, camera_pred, img_features = self.model(pcd_feature, img_feature)

                    if phase == 2 or phase == 3:

                        # ======================================================
                        # BACKPROJECTION → VOXELIZATION
                        # ======================================================
                        coords_cat, feats_cat, labels_pts_cat, inverse_cat, fusion_pred_cat, fusion_logits_cat, _ = \
                            self.build_sparse_inputs(lidar_pred,
                                lidar_last_feature, mapped_pointcloud, keep_poincloud,
                                unproj_labels, n_points
                            )

                        inputs = SparseTensor(coords=coords_cat, feats=feats_cat)       
                        
                        # ======================================================
                        # REFINE MODULE
                        # ======================================================

                        with torch.amp.autocast(device_type="cuda", enabled=False):
                            out = self.refine_module(inputs)   # (M,C)                

                        # --------------------------------------
                        # reconstrucción por punto original
                        # --------------------------------------
                        predict_pts = out[inverse_cat]     # (N_total, C)
                        
                        refine_logits = predict_pts                  # (N,C)
                        fusion_logits = feats_cat                    # ⚠️ importante si usas logits reales mejor

                        labels_pts = labels_pts_cat

                    if phase in (4, 5):

                        # ======================================================
                        # BACKPROJECTION → VOXELIZATION
                        # ======================================================
                        coords_cat, feats_cat, labels_pts_cat, inverse_cat, fusion_pred_cat, fusion_logits_cat, xyz_cat = \
                            self.build_sparse_inputs(lidar_pred,
                                lidar_last_feature, mapped_pointcloud, keep_poincloud,
                                unproj_labels, n_points
                            )

                        inputs = SparseTensor(coords=coords_cat, feats=feats_cat)       
                        
                        # ======================================================
                        # REFINE MODULE
                        # ======================================================

                        with torch.amp.autocast(device_type="cuda", enabled=False):
                            out = self.refine_module(inputs)   # (M,C)                

                        # --------------------------------------
                        # reconstrucción por punto original
                        # --------------------------------------
                        predict_pts = out[inverse_cat]     # (N_total, C)
                        
                        refine_logits = predict_pts                  # (N,C)
                        fusion_logits = feats_cat                    # ⚠️ importante si usas logits reales mejor

                        labels_pts = labels_pts_cat

                        # =========================================================
                        # BATCHED GLOBAL DESCRIPTORS
                        # =========================================================

                        refined_features = out.float()
                        semantic_logits = fusion_logits_cat.squeeze(0).float()
                        batch_ids = coords_cat[:, 0].long()
                        depth = torch.norm(xyz_cat, dim=1, keepdim=True)

                        (
                            descriptor_i,
                            descriptor_j,
                            descriptor_batch_ids,
                        ) = self._compute_descriptor_pair_by_batch(
                            refined_features=refined_features,
                            semantic_logits=semantic_logits,
                            xyz=xyz_cat,
                            batch_ids=batch_ids
                        )

                        # =========================================================
                        # CONTRASTIVE LOSS
                        # =========================================================

                        descriptor_metadata = None
                        if descriptor_i is not None:
                            descriptor_memory = self._get_descriptor_memory(
                                descriptor_i.device
                            )
                            descriptor_memory_metadata = (
                                self._get_descriptor_memory_metadata(
                                    descriptor_i.device
                                )
                            )
                            descriptor_metadata = (
                                self._build_descriptor_metadata(
                                    batch_metadata,
                                    descriptor_batch_ids,
                                    descriptor_i.device,
                                )
                            )
                            candidate_metadata = (
                                self._concat_descriptor_metadata(
                                    descriptor_metadata,
                                    descriptor_memory_metadata,
                                )
                            )
                            contrastive_dict = self.contrastive_loss(
                                descriptor_i.float(),
                                descriptor_j.float(),
                                z_memory=descriptor_memory,
                                query_metadata=descriptor_metadata,
                                candidate_metadata=candidate_metadata,
                            )

                            contrastive_loss = contrastive_dict["L_total"]
                            loss_contrastive_meter.update(
                                contrastive_loss.item(),
                                descriptor_i.shape[0],
                            )
                        else:
                            contrastive_dict = {}
                            contrastive_loss = torch.tensor(0.0, device=device)

                    # ======================================================
                    # COMPUTE LOSSES
                    # ======================================================
                    loss_fusion = torch.tensor(0.0, device=device)
                    loss_refine = torch.tensor(0.0, device=device)
                    loss_cam = torch.tensor(0.0, device=device)

                    if phase == 1:

                        loss_lov_point, loss_foc_point = self._computeClassifyLoss(
                            pred=lidar_pred,
                            label=input_label,
                            label_mask=input_mask
                        )

                        loss_fusion = loss_lov_point + loss_foc_point

                        loss_lov_cam, loss_foc_cam = self._computeClassifyLoss(
                            pred=camera_pred,
                            label=input_label,
                            label_mask=input_mask
                        )

                        loss_cam = loss_lov_cam + loss_foc_cam

                        total_loss = loss_lov_point + loss_foc_point + (loss_lov_cam + loss_foc_cam) *self.settings.lambda_

                    elif phase == 2:

                        predict = predict_pts.unsqueeze(0).permute(0, 2, 1)
                        labels = labels_pts_cat.unsqueeze(0)

                        valid_mask = labels >= 0                        

                        # 🔹 Lovasz + Focal (refinement)
                        loss_lov_point = self.criterion["lovasz_point"](predict, labels)
                        loss_foc_point = self.criterion["focal_loss_point"](predict, labels, mask=valid_mask)

                        loss_refine = loss_lov_point + loss_foc_point

                        # 🔹 Total
                        total_loss = loss_lov_point + 0.1 * loss_foc_point

                    elif phase == 3:    

                        loss_lov_point, loss_foc_point = self._computeClassifyLoss(
                            pred=lidar_pred,
                            label=input_label,
                            label_mask=input_mask
                        )

                        loss_fusion = loss_lov_point + loss_foc_point

                        loss_lov_cam, loss_foc_cam = self._computeClassifyLoss(
                            pred=camera_pred,
                            label=input_label,
                            label_mask=input_mask
                        )

                        loss_cam = loss_lov_cam + loss_foc_cam

                        predict = predict_pts.unsqueeze(0).permute(0, 2, 1)
                        labels = labels_pts_cat.unsqueeze(0)

                        valid_mask = labels >= 0                        

                        # 🔹 Lovasz + Focal (refinement)
                        loss_lov_point = self.criterion["lovasz_point"](predict, labels)
                        loss_foc_point = self.criterion["focal_loss_point"](predict, labels, mask=valid_mask)

                        loss_refine = loss_lov_point + 0.1 * loss_foc_point

                        total_loss = loss_fusion + loss_refine + loss_cam * self.settings.lambda_

                    elif phase == 4:

                        predict = predict_pts.unsqueeze(0).permute(0, 2, 1)
                        labels = labels_pts_cat.unsqueeze(0)
                        valid_mask = labels >= 0

                        loss_lov_point = self.criterion["lovasz_point"](predict, labels)
                        loss_foc_point = self.criterion["focal_loss_point"](predict, labels, mask=valid_mask)

                        loss_refine = loss_lov_point + 0.1 * loss_foc_point
                        
                        # =====================================================
                        # REFINEMENT + DESCRIPTOR CONTRASTIVE LOSS
                        # =====================================================

                        total_loss = (
                            loss_refine
                            +
                            self.settings.lambda_contrastive *
                            contrastive_loss
                        )                      

                    else:   

                        # =========================
                        # REFINE LOSS (Lovasz + Focal)
                        # =========================
                        predict = refine_logits.unsqueeze(0).permute(0, 2, 1)
                        labels = labels_pts.unsqueeze(0)

                        valid_mask = labels >= 0

                        loss_lov_point = self.criterion["lovasz_point"](predict, labels)
                        loss_foc_point = self.criterion["focal_loss_point"](predict, labels, mask=valid_mask)

                        loss_refine = loss_lov_point + 0.1 * loss_foc_point

                        # =========================
                        # FUSION LOSS (Lovasz + Focal)
                        # =========================
                        loss_lov_fusion, loss_foc_fusion = self._computeClassifyLoss(
                            pred=lidar_pred,
                            label=input_label,
                            label_mask=input_mask
                        )

                        loss_fusion = loss_lov_fusion + loss_foc_fusion

                        # =====================================================
                        # CONTRASTIVE LOSS
                        # =====================================================

                        loss_contrastive = contrastive_loss

                        # =========================
                        # TOTAL
                        # =========================
                        total_loss = (
                            loss_fusion
                            + loss_refine                            
                            + self.settings.lambda_contrastive * loss_contrastive
                        )                    

                    if self.settings.n_gpus > 1:
                        total_loss = total_loss.mean()   
                                                                                                
            else:
                raise ValueError("Mode invalid")      

            # measure accuracy and record loss
            loss = total_loss.mean()

            # # check output
            # measure accuracy and record loss
            with torch.no_grad():

                if phase == 1:

                    # ======================================================
                    # METRICAS SEPARADAS
                    # ======================================================   
                    preds = torch.argmax(lidar_pred, dim=1)             
                    fusion_pred = preds.argmax(dim=1)                                
                    self.metrics_fusion.addBatch(preds, input_label)                 
                    
                    mean_iou_fusion, class_iou_fusion = self.metrics_fusion.getIoU()
                    mean_acc_fusion, class_acc_fusion = self.metrics_fusion.getAcc()
                    mean_recall_fusion, class_recall_fusion = self.metrics_fusion.getRecall()
                    
                    # ================================================
                    #  IMAGE
                    # ================================================
                    argmax_img = camera_pred.argmax(dim=1)
                    self.metrics_img.addBatch(argmax_img, input_label)
                    mean_iou_img, class_iou_img = self.metrics_img.getIoU()
                    mean_acc_img, class_acc_img = self.metrics_img.getAcc()
                    mean_recall_img, class_recall_img = self.metrics_img.getRecall()

                    loss_fusion_lovasz_meter.update(loss_lov_point.item(), input_feature.size(0))
                    loss_fusion_focal_meter.update(loss_foc_point.item(), input_feature.size(0))
                    loss_fusion_meter.update(loss_fusion.item(), input_feature.size(0))

                    loss_img_meter.update(loss_lov_cam.item(), input_feature.size(0))

                elif phase == 2:

                    refine_pred = refine_logits.argmax(dim=1).unsqueeze(0)

                    self.metrics_refine.addBatch(
                        refine_pred,
                        labels_pts.unsqueeze(0)
                    )

                    mean_iou_pcd, class_iou_pcd = self.metrics_refine.getIoU()
                    mean_acc_pcd, class_acc_pcd = self.metrics_refine.getAcc()
                    mean_recall_pcd, class_recall_pcd = self.metrics_refine.getRecall()

                    loss_refine_meter.update(loss_refine.item(), input_feature.size(0))
                    loss_refine_lovasz_meter.update(loss_lov_point.item(), input_feature.size(0))
                    loss_refine_focal_meter.update(loss_foc_point.item(), input_feature.size(0))

                elif phase == 3:   
                    
                    #==================================================
                    #  FUSION
                    #==================================================
                    preds = torch.argmax(lidar_pred, dim=1)             
                    fusion_pred = preds.argmax(dim=1)                                
                    self.metrics_fusion.addBatch(preds, input_label)                 
                    
                    mean_iou_fusion, class_iou_fusion = self.metrics_fusion.getIoU()
                    mean_acc_fusion, class_acc_fusion = self.metrics_fusion.getAcc()
                    mean_recall_fusion, class_recall_fusion = self.metrics_fusion.getRecall()
                    
                    # ================================================
                    #  IMAGE
                    # ================================================
                    argmax_img = camera_pred.argmax(dim=1)
                    self.metrics_img.addBatch(argmax_img, input_label)
                    mean_iou_img, class_iou_img = self.metrics_img.getIoU()
                    mean_acc_img, class_acc_img = self.metrics_img.getAcc()
                    mean_recall_img, class_recall_img = self.metrics_img.getRecall()

                    loss_fusion_lovasz_meter.update(loss_lov_point.item(), input_feature.size(0))
                    loss_fusion_focal_meter.update(loss_foc_point.item(), input_feature.size(0))
                    loss_fusion_meter.update(loss_fusion.item(), input_feature.size(0))

                    loss_img_meter.update(loss_lov_cam.item(), input_feature.size(0))

                    refine_pred = refine_logits.argmax(dim=1).unsqueeze(0)

                    # -------------------------
                    # REFINE
                    # -------------------------
                    self.metrics_refine.addBatch(
                        refine_pred,
                        labels_pts.unsqueeze(0)
                    )

                    mean_iou_pcd, class_iou_pcd = self.metrics_refine.getIoU()
                    mean_acc_pcd, class_acc_pcd = self.metrics_refine.getAcc()
                    mean_recall_pcd, class_recall_pcd = self.metrics_refine.getRecall()

                    loss_refine_meter.update(loss_refine.item(), input_feature.size(0))
                    loss_refine_lovasz_meter.update(loss_lov_point.item(), input_feature.size(0))
                    loss_refine_focal_meter.update(loss_foc_point.item(), input_feature.size(0))

                elif phase == 4:

                    # The metric computation must be computed to the end of the epoch, bacause it doesn't make sense to
                    # compare the descriptor with respect to itself. 

                    refine_pred = refine_logits.argmax(dim=1).unsqueeze(0)
                    self.metrics_refine.addBatch(
                        refine_pred,
                        labels_pts.unsqueeze(0)
                    )

                    mean_iou_pcd, class_iou_pcd = self.metrics_refine.getIoU()
                    mean_acc_pcd, class_acc_pcd = self.metrics_refine.getAcc()
                    mean_recall_pcd, class_recall_pcd = self.metrics_refine.getRecall()

                    loss_refine_meter.update(
                        loss_refine.item(),
                        input_feature.size(0)
                    )                    

                    if descriptor_i is not None:
                        self.metric_descriptor.addBatch(
                            descriptor_i,
                            descriptor_j
                        )
                        if (
                            mode == "Validation"
                            and descriptor_metadata is not None
                        ):
                            self.metric_descriptor.addSpatialBatch(
                                descriptor_i,
                                descriptor_metadata["frame"],
                                descriptor_metadata["pose"],
                            )

                else:    

                    # -------------------------
                    # REFINEMENT
                    # -------------------------
                    refine_pred = refine_logits.argmax(dim=1).unsqueeze(0)
                    self.metrics_refine.addBatch(refine_pred, labels_pts.unsqueeze(0))

                    mean_iou_pcd, class_iou_pcd = self.metrics_refine.getIoU()
                    mean_acc_pcd, class_acc_pcd = self.metrics_refine.getAcc()
                    mean_recall_pcd, class_recall_pcd = self.metrics_refine.getRecall()

                    # -------------------------
                    # FUSION
                    # -------------------------
                    fusion_range_pred = torch.argmax(lidar_pred, dim=1)
                    self.metrics_fusion.addBatch(
                        fusion_range_pred,
                        input_label,
                    )

                    mean_iou_fusion, class_iou_fusion = self.metrics_fusion.getIoU()
                    mean_acc_fusion, class_acc_fusion = self.metrics_fusion.getAcc()
                    mean_recall_fusion, class_recall_fusion = self.metrics_fusion.getRecall()

                    # ================================================
                    #  IMAGE
                    # ================================================
                    argmax_img = camera_pred.argmax(dim=1)
                    self.metrics_img.addBatch(argmax_img, input_label)
                    mean_iou_img, class_iou_img = self.metrics_img.getIoU()
                    mean_acc_img, class_acc_img = self.metrics_img.getAcc()
                    mean_recall_img, class_recall_img = self.metrics_img.getRecall()

                    loss_refine_meter.update(loss_refine.item(), input_feature.size(0))
                    loss_fusion_meter.update(loss_fusion.item(), input_feature.size(0))

                    loss_img_meter.update(loss_cam.item(), input_feature.size(0))

                    if descriptor_i is not None:
                        self.metric_descriptor.addBatch(
                            descriptor_i,
                            descriptor_j
                        )
                        if (
                            mode == "Validation"
                            and descriptor_metadata is not None
                        ):
                            self.metric_descriptor.addSpatialBatch(
                                descriptor_i,
                                descriptor_metadata["frame"],
                                descriptor_metadata["pose"],
                            )
                        
            loss_meter.update(total_loss.item(), input_feature.size(0))

            if phase == 1:
                self.scheduler.step()

            """
            elif phase == 2:
                self.refine_scheduler.step()

            elif phase == 3:
                self.descriptor_scheduler.step()

            elif phase == 4:
                self.refine_scheduler.step()
                self.descriptor_scheduler.step()

            self.aux_scheduler.step()
            """
            # timer logger ----------------------------------------
            t_process_end = time.time()

            data_cost_time = t_process_start - t_start
            process_cost_time = t_process_end - t_process_start

            self.remain_time.update(cost_time=(time.time()-t_start), mode=mode)
            remain_time = datetime.timedelta(
            seconds=self.remain_time.getRemainTime(
                    epoch=epoch, iters=batch_idx, total_iter=total_iter, mode=mode
                ))
            t_start = time.time()

            if self.recorder is not None:
                
                if phase == 1:
                    lr = lidar_lr
                    log_str = ">>> {} E[{:03d}|{:03d}] I[{:04d}|{:04d}] DT[{:.3f}] PT[{:.3f}] ".format(
                        mode, self.settings.n_epochs, epoch+1, total_iter, batch_idx+1, data_cost_time, process_cost_time)

                    log_str += "LR Fusion {:.6f} ".format(lr)

                    log_str += "Fusion Loss {:.4f} Fusion Acc {:.4f} Fusion IoU {:.4f} ".format(
                        loss_fusion_meter.avg,
                        mean_acc_fusion.item(),
                        mean_iou_fusion.item()
                    )

                    log_str += "Img Acc {:.4f} Img IoU {:.4f} ".format(
                        mean_acc_img.item(),
                        mean_iou_img.item()
                    )

                elif phase == 2:
                    lr = refine_lr
                    log_str = ">>> {} E[{:03d}|{:03d}] I[{:04d}|{:04d}] DT[{:.3f}] PT[{:.3f}] ".format(
                        mode, self.settings.n_epochs, epoch+1, total_iter, batch_idx+1, data_cost_time, process_cost_time)

                    log_str += "LR Ref {:.6f} ".format(lr)

                    log_str += "Refine Loss {:.4f} Refine Acc {:.4f} ".format(
                        loss_refine_meter.avg,
                        mean_acc_pcd.item()
                    ) 

                elif phase == 3:  
                    lr1 = lidar_lr
                    lr2 = refine_lr
                    log_str = ">>> {} E[{:03d}|{:03d}] I[{:04d}|{:04d}] DT[{:.3f}] PT[{:.3f}] ".format(
                    mode, self.settings.n_epochs, epoch+1, total_iter, batch_idx+1, data_cost_time, process_cost_time)

                    log_str += "LR Fussion {:.6f} LR Ref {:.6f} ".format(lr1, lr2)

                    log_str += "Refine Loss {:.4f} Fusion Loss {:.4f}".format(
                        loss_refine_meter.avg,
                        loss_fusion_meter.avg,
                    )

                    log_str += " Refine Acc {:.4f} Fusion Acc {:.4f} IoU {:.4f} ".format(
                        mean_acc_pcd.item(),
                        mean_acc_fusion.item(),
                        mean_iou_pcd.item()
                    )

                    log_str += "Img Acc {:.4f} Img IoU {:.4f} ".format(
                        mean_acc_img.item(),
                        mean_iou_img.item()
                    )

                elif phase == 4:
                    lr = descriptor_lr    

                    log_str = ">>> {} E[{:03d}|{:03d}] I[{:04d}|{:04d}] DT[{:.3f}] PT[{:.3f}] ".format(
                    mode, self.settings.n_epochs, epoch+1, total_iter, batch_idx+1, data_cost_time, process_cost_time)

                    log_str += "LR Descr {:.6f} ".format(lr)                    

                else:
                    lr = descriptor_lr
                    log_str = (
                        ">>> {} E[{:03d}|{:03d}] I[{:04d}|{:04d}] "
                        "DT[{:.3f}] PT[{:.3f}] "
                    ).format(
                        mode,
                        self.settings.n_epochs,
                        epoch + 1,
                        total_iter,
                        batch_idx + 1,
                        data_cost_time,
                        process_cost_time,
                    )
                    log_str += (
                        "Joint Loss {:.4f} Fusion IoU {:.4f} "
                        "Refine IoU {:.4f} ContrastiveLoss {:.4f} "
                    ).format(
                        loss_meter.avg,
                        mean_iou_fusion.item(),
                        mean_iou_pcd.item(),
                        loss_contrastive_meter.avg,
                    )

                log_str += "RT {}".format(remain_time)
                self.recorder.logger.info(log_str)

            if self.settings.is_debug:
                break  

        # tensorboard logger
        if self.recorder is not None:

            if phase == 1:
                # -------------------------
                # LR
                # -------------------------
                self.recorder.tensorboard.add_scalar(f"{mode}/lr", lr, epoch)

                # -------------------------
                # FUSION
                # -------------------------
                self.recorder.tensorboard.add_scalar(f"{mode}/Fusion/Loss", loss_fusion_meter.avg, epoch)
                self.recorder.tensorboard.add_scalar(f"{mode}/Fusion/Acc", mean_acc_fusion.item(), epoch)
                self.recorder.tensorboard.add_scalar(f"{mode}/Fusion/IoU", mean_iou_fusion.item(), epoch)

                # -------------------------
                # IMAGE
                # -------------------------
                self.recorder.tensorboard.add_scalar(f"{mode}/Image/Acc", mean_acc_img.item(), epoch)
                self.recorder.tensorboard.add_scalar(f"{mode}/Image/IoU", mean_iou_img.item(), epoch)

            elif phase == 2:
                # -------------------------
                # LR
                # -------------------------
                self.recorder.tensorboard.add_scalar(f"{mode}/lr", lr, epoch)

                # -------------------------
                # REFINEMENT
                # -------------------------
                self.recorder.tensorboard.add_scalar(f"{mode}/Refine/Loss", loss_refine_meter.avg, epoch)
                self.recorder.tensorboard.add_scalar(f"{mode}/Refine/Acc", mean_acc_pcd.item(), epoch)
                self.recorder.tensorboard.add_scalar(f"{mode}/Refine/IoU", mean_iou_pcd.item(), epoch)

            elif phase == 3:
                # -------------------------
                # LR Fusion
                # -------------------------
                self.recorder.tensorboard.add_scalar(f"{mode}/lr/Fusion", lr1, epoch)
                self.recorder.tensorboard.add_scalar(f"{mode}/lr/Refinement", lr2, epoch)

                # -------------------------
                # FUSION
                # -------------------------
                self.recorder.tensorboard.add_scalar(f"{mode}/Fusion/Loss", loss_fusion_meter.avg, epoch)
                self.recorder.tensorboard.add_scalar(f"{mode}/Fusion/Acc", mean_acc_fusion.item(), epoch)
                self.recorder.tensorboard.add_scalar(f"{mode}/Fusion/IoU", mean_iou_fusion.item(), epoch)

                # -------------------------
                # IMAGE
                # -------------------------
                self.recorder.tensorboard.add_scalar(f"{mode}/Image/Acc", mean_acc_img.item(), epoch)
                self.recorder.tensorboard.add_scalar(f"{mode}/Image/IoU", mean_iou_img.item(), epoch)

                # -------------------------
                # REFINEMENT
                # -------------------------
                self.recorder.tensorboard.add_scalar(f"{mode}/Refine/Loss", loss_refine_meter.avg, epoch)
                self.recorder.tensorboard.add_scalar(f"{mode}/Refine/Acc", mean_acc_pcd.item(), epoch)
                self.recorder.tensorboard.add_scalar(f"{mode}/Refine/IoU", mean_iou_pcd.item(), epoch)    

            elif phase == 4:    
                self.recorder.tensorboard.add_scalar(f"{mode}/lr/Refinement", refine_lr, epoch)
                self.recorder.tensorboard.add_scalar(f"{mode}/lr/Descriptor", descriptor_lr, epoch)
                self.recorder.tensorboard.add_scalar(f"{mode}/Refine/Loss", loss_refine_meter.avg, epoch)
                self.recorder.tensorboard.add_scalar(f"{mode}/Refine/Acc", mean_acc_pcd.item(), epoch)
                self.recorder.tensorboard.add_scalar(f"{mode}/Refine/IoU", mean_iou_pcd.item(), epoch)
                self.recorder.tensorboard.add_scalar(f"{mode}/Descriptor/Loss", contrastive_loss.item(), epoch)
                

            else:        
                # -------------------------
                # LR
                # -------------------------
                self.recorder.tensorboard.add_scalar(f"{mode}/lr", lr, epoch)

                # -------------------------
                # REFINEMENT
                # -------------------------
                self.recorder.tensorboard.add_scalar(f"{mode}/Refine/Loss", loss_refine_meter.avg, epoch)
                self.recorder.tensorboard.add_scalar(f"{mode}/Refine/Acc", mean_acc_pcd.item(), epoch)
                self.recorder.tensorboard.add_scalar(f"{mode}/Refine/IoU", mean_iou_pcd.item(), epoch)

                # -------------------------
                # FUSION
                # -------------------------
                self.recorder.tensorboard.add_scalar(f"{mode}/Fusion/Loss", loss_fusion_meter.avg, epoch)
                self.recorder.tensorboard.add_scalar(f"{mode}/Fusion/Acc", mean_acc_fusion.item(), epoch)

                # -------------------------
                # IMAGE (opcional)
                # -------------------------
                if "PMFNet" in self.settings.net_type:
                    self.recorder.tensorboard.add_scalar(f"{mode}/Image/Acc", mean_acc_img.item(), epoch)

            if phase in (2, 3, 4, 5):
                for i, (_, v) in enumerate(self.mapped_cls_name.items()):
                    self.recorder.tensorboard.add_scalar(
                        f"{mode}/Refine/Class_{i:02d}_{v}_IoU",
                        class_iou_pcd[i].item(),
                        epoch
                    )
                    
            if (
                self.settings.save_tensorboard_images
                and epoch % self.settings.print_frequency == 0
            ):

               # img log
                for i in range(pcd_feature.size(1)):
                    self.recorder.tensorboard.add_image(
                        "{}_PCDFeature_{}".format(mode, i), pcd_feature[0, i:i+1].cpu(), epoch)

                if camera_pred is not None:
                    for i in range(camera_pred.size(1)):
                        self.recorder.tensorboard.add_image(
                            "{}_RGBPred_cls_{:02d}_{}".format(mode, i, self.mapped_cls_name[i]), camera_pred[0, i:i+1].cpu(), epoch)

                for i in range(lidar_pred.size(1)):
                    self.recorder.tensorboard.add_image(
                        "{}_Pred_cls_{:02d}_{}".format(mode, i, self.mapped_cls_name[i]), lidar_pred[0, i:i+1].cpu(), epoch)

                for i in range(lidar_pred.size(1)):
                    self.recorder.tensorboard.add_image("{}_Label_cls_{:02d}_{}".format(
                        mode, i, self.mapped_cls_name[i]), input_label[0:1].eq(i).cpu(), epoch)

                self.recorder.tensorboard.add_image(
                    "{}_RGB".format(mode), img_feature[0].cpu(), epoch) 

            if phase == 1:
                log_str = ">>> {} Fusion Loss {:.4f} Fusion Acc {:.4f} Fusion IoU {:.4f}".format(
                    mode,
                    loss_fusion_meter.avg,
                    mean_acc_fusion.item(),
                    mean_iou_fusion.item()
                )

                log_str += "Img Acc {:.4f} Img IoU {:.4f} ".format(
                    mean_acc_img.item(),
                    mean_iou_img.item()
                )

            elif phase == 2:
                log_str = ">>> {} Refine Loss {:.4f} Refine Acc {:.4f} Refine IoU {:.4f}".format(
                    mode,
                    loss_refine_meter.avg,
                    mean_acc_pcd.item(),
                    mean_iou_pcd.item()
                )

            
            elif phase == 3:
                log_str = ">>> {} Refine Loss {:.4f} Fusion Loss {:.4f}".format(
                    mode,
                    loss_refine_meter.avg,
                    loss_fusion_meter.avg,
                )

                log_str += " Refine Acc {:.4f} Fusion Acc {:.4f} IoU {:.4f}".format(
                    mean_acc_pcd.item(),
                    mean_acc_fusion.item(),
                    mean_iou_pcd.item()
                )

                log_str += "Img Acc {:.4f} Img IoU {:.4f} ".format(
                    mean_acc_img.item(),
                    mean_iou_img.item()
                )

            elif phase == 4:

                # Compute the metrics
                metrics = self.metric_descriptor.computeMetrics()

                self._append_descriptor_metrics_csv(
                    mode=mode,
                    epoch=epoch,
                    refine_lr=refine_lr,
                    descriptor_lr=lr,
                    loss_refine=loss_refine_meter.avg,
                    contrastive_loss=contrastive_loss.item(),
                    mean_acc_pcd=mean_acc_pcd.item(),
                    mean_iou_pcd=mean_iou_pcd.item(),
                    metrics=metrics
                )

                log_str = ">>> {} Refine Loss {:.4f} ContrastiveLoss {:.4f}".format(
                    mode,
                    loss_refine_meter.avg,
                    contrastive_loss.item()
                )    

                log_str += "LR Ref {:.6f} LR Descr {:.6f} ".format(refine_lr, lr)

                log_str += "Refine Acc {:.4f} Refine IoU {:.4f} ".format(
                    mean_acc_pcd.item(),
                    mean_iou_pcd.item()
                )

                log_str += "Top1 {:.4f} Recall_1 {:.4f} Recall_5 {:.4f} Recall_10 {:.4f} ".format(
                    metrics["top1"], metrics["recall"][1], metrics["recall"][5], metrics["recall"][10]
                )

                log_str += "Pos_sim {:.4f} Neg_sim {:.4f} Emb_std {:.4f} ".format(
                    metrics["positive_similarity"], metrics["negative_similarity"], metrics["embedding_std"]
                )

                self.recorder.tensorboard.add_scalar(f"{mode}/lr/Descriptor", lr, epoch)

                self.recorder.tensorboard.add_scalar(f"{mode}/Descriptor/Top1", metrics["top1"], epoch)
                self.recorder.tensorboard.add_scalar(f"{mode}/Descriptor/Recall_1",  metrics["recall"][1], epoch)
                self.recorder.tensorboard.add_scalar(f"{mode}/Descriptor/Recall_5",  metrics["recall"][5], epoch)
                self.recorder.tensorboard.add_scalar(f"{mode}/Descriptor/Recall_10", metrics["recall"][10], epoch)
                self.recorder.tensorboard.add_scalar(f"{mode}/Descriptor/Pos_sim",   metrics["positive_similarity"], epoch)
                self.recorder.tensorboard.add_scalar(f"{mode}/Descriptor/Neg_sim",   metrics["negative_similarity"], epoch)
                self.recorder.tensorboard.add_scalar(f"{mode}/Descriptor/Emd_std",   metrics["embedding_std"], epoch)

            elif phase == 5:
                metrics = self.metric_descriptor.computeMetrics()
                self._append_descriptor_metrics_csv(
                    mode=mode,
                    epoch=epoch,
                    refine_lr=refine_lr,
                    descriptor_lr=descriptor_lr,
                    loss_refine=loss_refine_meter.avg,
                    contrastive_loss=loss_contrastive_meter.avg,
                    mean_acc_pcd=mean_acc_pcd.item(),
                    mean_iou_pcd=mean_iou_pcd.item(),
                    metrics=metrics,
                )
                log_str = (
                    ">>> {} Joint Loss {:.4f} Fusion IoU {:.4f} "
                    "Refine IoU {:.4f} Top1 {:.4f} Recall_10 {:.4f} "
                    "SpatialRecall_10 {:.4f}"
                ).format(
                    mode,
                    loss_meter.avg,
                    mean_iou_fusion.item(),
                    mean_iou_pcd.item(),
                    metrics["top1"],
                    metrics["recall"][10],
                    metrics["spatial_recall"][10],
                )
                self.recorder.tensorboard.add_scalar(
                    f"{mode}/Descriptor/Top1", metrics["top1"], epoch
                )
                self.recorder.tensorboard.add_scalar(
                    f"{mode}/Descriptor/Recall_10", metrics["recall"][10], epoch
                )
            
            self.recorder.logger.info(log_str)

        if self.settings.save_batch_features:
            epoch_summary = {
                "epoch": epoch,
                "total_loss_mean": float(np.mean(epoch_logs["total_loss"])),
                "total_loss_std": float(np.std(epoch_logs["total_loss"])),
                "loss_refine_mean": float(np.mean(epoch_logs["loss_refine"])),
                "loss_refine_std": float(np.std(epoch_logs["loss_refine"])),
                "loss_fusion_mean": float(np.mean(epoch_logs["loss_fusion"])),
                "loss_fusion_std": float(np.std(epoch_logs["loss_fusion"])),
                "loss_2d_mean": float(np.mean(epoch_logs["loss_2d"])),
                "loss_2d_std": float(np.std(epoch_logs["loss_2d"])),
                "loss_contrastive_mean": float(
                    np.mean(epoch_logs["loss_contrastive"])
                ),
                "loss_contrastive_std": float(
                    np.std(epoch_logs["loss_contrastive"])
                ),
            }
            os.makedirs(self.settings.batch_logs_path, exist_ok=True)
            save_path = os.path.join(
                self.settings.batch_logs_path,
                f"loss_epoch_{epoch}.pt"
            )
            torch.save(epoch_summary, save_path)

        if phase == 1 or phase == 3:
            mean_iou = mean_iou_fusion
            mean_acc = mean_acc_fusion
            mean_recall = mean_recall_fusion
            class_iou = class_iou_fusion
        elif phase == 2:
            mean_iou = mean_iou_pcd
            mean_acc = mean_acc_pcd
            mean_recall = mean_recall_pcd
            class_iou = class_iou_pcd
        elif phase in (4, 5):
            mean_iou = mean_iou_pcd
            mean_acc = mean_acc_pcd
            mean_recall = mean_recall_pcd
            class_iou = class_iou_pcd
        else:
            raise ValueError(f"Unknown phase: {phase}")    
        
        result_metrics = {
            "Acc": mean_acc.item(),
            "IOU": mean_iou.item(),
            "Recall": mean_recall.item(),
            "class_iou": [float(value) for value in class_iou.cpu().tolist()],
            "last": 0,
            "phase": phase            
        }
        if phase in (4, 5):
            result_metrics["descriptor"] = {
                "top1": float(metrics["top1"]),
                "recall": {
                    str(key): float(value)
                    for key, value in metrics["recall"].items()
                },
                "spatial_recall": {
                    str(key): float(value)
                    for key, value in metrics["spatial_recall"].items()
                },
                "spatial_queries": int(metrics["spatial_queries"]),
                "positive_similarity": float(
                    metrics["positive_similarity"]
                ),
                "negative_similarity": float(
                    metrics["negative_similarity"]
                ),
                "embedding_std": float(metrics["embedding_std"]),
                "num_descriptors": int(metrics["num_descriptors"]),
            }

        return result_metrics
