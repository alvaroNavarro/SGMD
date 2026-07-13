import argparse
import datetime
try:
    from .option import Option
except ImportError:
    from option import Option
import os
os.environ.setdefault("PC_PROCESSOR_MINIMAL_IMPORT", "1")
import torch
import pc_processor
import time
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from torchsparse import SparseTensor

from tqdm import tqdm

from pc_processor.checkpoint import Recorder
from pc_processor.PointRefine.spvcnn import SPVCNN
from pc_processor.descriptor.semantic_learning_descriptor import SemanticGuidedDescriptorHead

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ==========================================================
# DESCRIPTOR EVALUATION
# ==========================================================
class DescriptorsGeneration(object):

    def __init__(
        self,
        settings: Option,
        model: nn.Module,
        refine_module: nn.Module,
        descriptor_head: nn.Module,
        val_loader: torch.utils.data.DataLoader,
        recorder: Recorder,
        device: torch.device,
        save_path="./descriptor_eval"
    ):

        self.settings = settings
        self.model = model
        self.refine_module = refine_module
        self.descriptor_head = descriptor_head
        self.val_loader = val_loader
        self.device = device
        self.recorder = recorder

        self.model.to(self.device)
        self.refine_module.to(self.device)  
        self.descriptor_head.to(self.device)

        self.save_path = save_path

    # ---------------------------------------------------------------------------------------------
    # AUXILIARY FUNCTION TO COMPUTE THE SPARSE INPUTS
    #----------------------------------------------------------------------------------------------
    def build_sparse_inputs(self, lidar_pred, lidar_feat, mapped_pc, keep_pc, n_points):

        all_coords, all_feats = [], []
        all_fusion_logits = []
        all_xyz = []

        B, C, H, W = lidar_feat.shape

        for b in range(B):

            N = n_points[b]
            if N == 0:
                continue

            px = mapped_pc[b, :N, 0].long().clamp(0, H-1)
            py = mapped_pc[b, :N, 1].long().clamp(0, W-1)

            feat_2d = lidar_feat[b]
            feat_pts = feat_2d[:, px, py].permute(1, 0)

            logits_2d = lidar_pred[b]
            fusion_pts = logits_2d[:, px, py].permute(1, 0)

            feat_pts = F.normalize(feat_pts, p=2, dim=1)

            xyz = keep_pc[b, :N, :3].to(self.device)

            voxel_size = 0.06
            coords = torch.floor(xyz / voxel_size).int()
            coords -= coords.min(0, keepdim=True)[0]

            coords_unique, inverse = torch.unique(
                coords, return_inverse=True, dim=0
            )

            inverse = inverse.to(self.device)

            num_vox = coords_unique.shape[0]

            feats_unique = torch.zeros((num_vox, C), device=feat_pts.device)
            counts = torch.zeros(num_vox, device=feat_pts.device)

            feats_unique.index_add_(0, inverse, feat_pts)
            counts.index_add_(0, inverse, torch.ones_like(feat_pts[:, 0]))

            feats_unique = feats_unique / counts.unsqueeze(1).clamp(min=1)

            # =====================================================
            # VOXEL SEMANTIC LOGITS
            # =====================================================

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

            batch_col = torch.full((num_vox, 1), b, dtype=torch.int, device=coords.device)
            coords_unique = torch.cat([batch_col, coords_unique], dim=1)

            all_coords.append(coords_unique)
            all_feats.append(feats_unique)
            all_fusion_logits.append(fusion_logits_unique)
            all_xyz.append(xyz_unique)

        return (
            torch.cat(all_coords),
            torch.cat(all_feats),
            torch.cat(all_fusion_logits).unsqueeze(0),
            torch.cat(all_xyz)
        )    
    
    # ==========================================================
    # LOAD POSES FROM DATASET
    # ==========================================================
    def load_poses(self, pose_file):

        poses = []

        with open(pose_file, "r") as f:

            lines = f.readlines()

            for line in lines:

                values = np.array(
                    line.strip().split(),
                    dtype=np.float32
                )

                T = np.eye(4, dtype=np.float32)
                T[:3, :4] = values.reshape(3, 4)
                poses.append(T)

        return torch.from_numpy(np.stack(poses))

    # =========================================================
    # EXTRACT DESCRIPTORS
    # =========================================================

    @torch.no_grad()
    def extract_descriptors(self):

        self.model.eval()
        self.refine_module.eval()
        self.descriptor_head.eval()

        descriptors = []
        frame_ids = []
        seq_id = "{:02d}".format(self.settings.sequence)

        all_poses = self.load_poses(
            os.path.join(self.settings.data_root, seq_id + "/poses.txt")
        )

        print("\nExtracting descriptors...\n")

        t_start = time.time()
        feature_mean = torch.tensor(
            self.settings.config["sensor"]["pcd_mean"],
            device=self.device,
        ).unsqueeze(0).unsqueeze(2).unsqueeze(2)
        feature_std = torch.tensor(
            self.settings.config["sensor"]["pcd_stds"],
            device=self.device,
        ).unsqueeze(0).unsqueeze(2).unsqueeze(2)
        
        pbar = tqdm(total=len(self.val_loader))

        for batch_idx, batch in enumerate(self.val_loader):
            if len(batch) == 8:
                (
                    input_feature,
                    input_mask,
                    input_label,
                    mapped_pointcloud,
                    keep_poincloud,
                    unproj_labels,
                    n_points,
                    metadata,
                ) = batch
            else:
                (
                    input_feature,
                    input_mask,
                    input_label,
                    mapped_pointcloud,
                    keep_poincloud,
                    unproj_labels,
                    n_points,
                ) = batch
                metadata = None

            # =====================================================
            # LOAD BATCH
            # =====================================================

            t_process_start = time.time()

            input_feature = input_feature.to(self.device)
            input_mask = input_mask.to(self.device)

            h_pad = int(np.ceil(input_feature.size(2) / 64.0) * 64 - input_feature.size(2))
            w_pad = int(np.ceil(input_feature.size(3) / 64.0) * 64 - input_feature.size(3))
            padding_layer = torch.nn.ZeroPad2d(
                (w_pad // 2, w_pad - w_pad // 2, h_pad // 2, h_pad - h_pad // 2)
            )
            input_feature = padding_layer(input_feature)
            input_mask = padding_layer(input_mask)

            input_feature[:, 0:5] = (
                input_feature[:, 0:5] - feature_mean) / feature_std * \
                input_mask.unsqueeze(1).expand_as(input_feature[:, 0:5])
            
            pcd_feature = input_feature[:, 0:5]
            img_feature = input_feature[:, 5:8]

            input_label = input_label.to(self.device).long()

            # =====================================================
            # FORWARD
            # =====================================================

            lidar_pred, lidar_last_feature, _, _ = self.model(pcd_feature, img_feature)

            # =====================================================
            # SPARSE INPUTS
            # =====================================================

            coords_cat, feats_cat, fusion_logits_cat, xyz_cat = \
                self.build_sparse_inputs(
                    lidar_pred,
                    lidar_last_feature,
                    mapped_pointcloud,
                    keep_poincloud,
                    n_points
                )

            # =====================================================
            # SPARSE TENSOR
            # =====================================================

            inputs = SparseTensor(
                coords=coords_cat,
                feats=feats_cat
            )

            # =====================================================
            # REFINE MODULE
            # =====================================================

            out = self.refine_module(inputs)

            # =====================================================
            # FEATURES
            # =====================================================

            refined_features = out.float()
            semantic_logits = fusion_logits_cat.squeeze(0).float()
            semantic_probs = F.softmax(semantic_logits, dim=-1)

            # =====================================================
            # DEPTH
            # =====================================================

            depth = torch.norm(
                xyz_cat.float(),
                dim=1,
                keepdim=True
            )

            # =====================================================
            # ALIGN
            # =====================================================

            N_valid = min(
                refined_features.shape[0],
                semantic_probs.shape[0],
                depth.shape[0]
            )

            refined_features = refined_features[:N_valid]
            depth = depth[:N_valid]
            semantic_probs = semantic_probs[:N_valid]

            # =====================================================
            # BATCH DIMENSION
            # =====================================================

            refined_features = refined_features.unsqueeze(0)
            semantic_probs = semantic_probs.unsqueeze(0)
            depth = depth.unsqueeze(0)

            # =====================================================
            # DESCRIPTOR
            # =====================================================

            descriptor = self.descriptor_head(
                refined_features,
                depth,
                semantic_probs
            )

            descriptor = descriptor.squeeze(0)

            descriptors.append(
                descriptor.cpu()
            )

            frame_ids.append(batch_idx)

            t_proces_end = time.time()
            process_time = t_proces_end-t_process_start
            data_time = t_process_start - t_start
            t_start = time.time()

            pbar.set_postfix({
                    "Datatime": "{:0.3f}".format(data_time),
                    "ProcessTime" : "{:0.3f}".format(process_time)
                })
            pbar.update(1)

        pbar.close()
        descriptors = torch.stack(descriptors)
        frame_ids = torch.tensor(frame_ids, dtype=torch.long)
        poses = all_poses[frame_ids]

        return descriptors, frame_ids, poses

    def evaluate(self):

        descriptors, frame_ids, poses = self.extract_descriptors()

        # =====================================================
        # SAVE DESCRIPTORS
        # =====================================================
        torch.save(
            {
                "schema_version": 1,
                "sequence_id": self.settings.sequence,
                "descriptors": descriptors,
                "frame_ids": frame_ids,
                "poses": poses,
                "metadata": {
                    "descriptor_dim": int(descriptors.shape[1]),
                    "checkpoint": self.settings.pretrained_model,
                },
            },
            os.path.join(
                self.save_path,
                "descriptors.pt"
            )
        )

        print(
            "Saved {} descriptors to {}".format(
                descriptors.shape[0],
                os.path.join(self.save_path, "descriptors.pt"),
            )
        )

# ==========================================================
# EXPERIMENT CLASS
# ==========================================================
class Experiment(object):
    def __init__(self, settings: Option):
        self.settings = settings
        # init gpu
        os.environ["CUDA_VISIBLE_DEVICES"] = self.settings.gpu
        self.settings.check_path()
        if self.settings.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "Descriptor extraction requires CUDA and TorchSparse."
            )
        # set random seed
        torch.manual_seed(self.settings.seed)
        if self.settings.device == "cuda":
            torch.cuda.manual_seed(self.settings.seed)
            torch.cuda.set_device(0)
            torch.backends.cudnn.benchmark = True
        self.recorder = pc_processor.checkpoint.Recorder(
            self.settings, self.settings.save_path, use_tensorboard=False)
        self.device = torch.device(self.settings.device)
        
        # init model
        [self.model, self.refine_module, self.descriptor_head] = self._initModel()

        # load checkpoint
        self._loadCheckpoint()

        # init dataloader
        self.val_loader, _ = self._initDataloader()

        # init inference
        self.descriptor = DescriptorsGeneration(
            self.settings,
            self.model,
            self.refine_module,
            self.descriptor_head,
            self.val_loader,
            self.recorder,
            self.device,
            save_path=self.settings.save_path
        )

    # ==========================================================
    # INITIALIZATION OF DATALOADER
    # ==========================================================    
    def _initDataloader(self):
        if self.settings.dataset == "SemanticKitti":
            valset = pc_processor.dataset.semantic_kitti.SemanticKitti(
                root=self.settings.data_root,
                sequences=[self.settings.sequence],
                config_path=self.settings.dataset_config_path,
                has_label=self.settings.has_label,
                has_image=True
            )
        else:
            raise ValueError(
                "invalid dataset: {}".format(self.settings.dataset))

        val_perspective_loader = pc_processor.dataset.semanticKITTI_refine_PerspectiveViewLoader(
            dataset=valset,
            config=self.settings.config,
            is_train=False,
            return_uproj=True)

        val_loader = torch.utils.data.DataLoader(
            val_perspective_loader,
            batch_size=1,
            num_workers=self.settings.n_threads,
            shuffle=False,
            drop_last=False
        )

        return val_loader, val_perspective_loader    

    # ==========================================================
    # INITIALIZATION OF MODEL   
    # ==========================================================
    def _initModel(self):
        # init model
        if self.settings.net_type == "MultimodalPerceptionNet":
           model = pc_processor.models.MultiModalPerceptionNet(
                pcd_channels=5,
                img_channels=3,
                nclasses=self.settings.n_classes,
                base_channels=self.settings.base_channels,
                image_backbone=self.settings.img_backbone,
                imagenet_pretrained=self.settings.imagenet_pretrained,
                fusion_module=self.settings.fusion_module,
        )
        else:
            raise ValueError("invalid model: {}".format(
                self.settings.net_type))
        
        refine_module = SPVCNN(num_classes=self.settings.n_classes,
                                    cr=1.0,
                                    pres=0.05,
                                    vres=0.05)
        
        descriptor_head = SemanticGuidedDescriptorHead(
            in_channels=self.settings.n_classes,
            hidden_dim=self.settings.descriptor_hidden_dim,
            embed_dim=self.settings.descriptor_output_dim,
            semantic_dim=self.settings.n_classes
        )

        return [model, refine_module, descriptor_head]

    # ==========================================================
    # LOAD CHECKPOINT
    # ==========================================================
    def _loadCheckpoint(self):
        if self.settings.pretrained_model is not None:
            if not os.path.isfile(self.settings.pretrained_model):
                raise FileNotFoundError("pretrained model not found: {}".format(
                    self.settings.pretrained_model))
            state_dict = torch.load(
                self.settings.pretrained_model, map_location="cpu")
            self.model.load_state_dict(state_dict["model"], strict=False)
            self.refine_module.load_state_dict(state_dict["refine_module"], strict=False)
            self.descriptor_head.load_state_dict(state_dict["descriptor_head"], strict=False)

            if self.recorder is not None:
                self.recorder.logger.info(
                    "loading pretrained weight from: {}".format(self.settings.pretrained_model))

    # ==========================================================
    # RUN EVALUATION
    # =========================================================            
    def run(self):
        t_start = time.time()
        self.descriptor.evaluate()        
        cost_time = time.time() - t_start
        self.recorder.logger.info("==== total cost time: {}".format(
            datetime.timedelta(seconds=cost_time)))    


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
