# inference and save result to file, report pointwise result

import os
os.environ.setdefault("PC_PROCESSOR_MINIMAL_IMPORT", "1")
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import enum
import torch
try:
    from .option import Option
except ImportError:
    from option import Option
import argparse
import torch.nn as nn
import datetime
import pc_processor
from pc_processor.checkpoint import Recorder
import numpy as np
import time
import math
from prettytable import PrettyTable
from tqdm import tqdm
import sys

# Esto busca la carpeta raíz 'PMF' basándose en la ubicación de este archivo
root_path = os.path.abspath(os.path.join(os.path.dirname(__file__)))

if root_path not in sys.path:
    sys.path.append(root_path)

# Ahora puedes importar usando la ruta completa desde la raíz
#from visualize import visualize_prediction


class Inference(object):
    def __init__(self, settings: Option, model: nn.Module, recorder: Recorder):
        self.settings = settings
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = model.to(self.device)
        self.recorder = recorder
        self.knn_flag = settings.config["post"]["KNN"]["use"]

        self.knn_post = pc_processor.postproc.KNN(
            params=settings.config["post"]["KNN"]["params"],
            nclasses=self.settings.n_classes)

        self.val_loader, self.pv_loader = self._initDataloader()
        self.prediction_path = os.path.join(self.settings.save_path, "preds")

        self.evaluator = pc_processor.metrics.IOUEval(
            n_classes=self.settings.n_classes, device=torch.device("cpu"), ignore=[0])
        self.pixel_eval = pc_processor.metrics.IOUEval(
            n_classes=self.settings.n_classes, device=torch.device("cpu"), ignore=[0])
        if self.knn_flag:
            self.recorder.logger.info("using KNN Post Process")

    def _initDataloader(self):
        if self.settings.dataset == "SemanticKitti":
            valset = pc_processor.dataset.semantic_kitti.SemanticKitti(
                root=self.settings.data_root,
                sequences=[self.settings.sequence],
                config_path=self.settings.dataset_config_path,
                has_label=self.settings.has_label,
                has_image=True
            )
        elif self.settings.dataset == "UVDataset":
            uv_config = self.settings.config["uv"]
            valset = pc_processor.dataset.uv_dataset.UVDataset(
                root=self.settings.data_root,
                config_path=os.path.join(
                    root_path,
                    "..",
                    "..",
                    "pc_processor",
                    "dataset",
                    "semantic_kitti",
                    "semantic-kitti.yaml",
                ),
                camera_dir=uv_config.get("camera_dir", "image_00"),
                intrinsic_path=uv_config.get("intrinsic_path"),
                extrinsic_path=uv_config.get("extrinsic_path"),
                image_offset=uv_config.get("image_offset", 1),
                intensity_scale=uv_config.get("intensity_scale", 255.0),
                sequence_id=uv_config.get("sequence_id"),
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

    def run(self):
        dataloader = self.val_loader
        self.model.eval()
        self.evaluator.reset()
        self.pixel_eval.reset()
    
        with torch.no_grad():
            t_start = time.time()
            feature_mean = torch.Tensor(self.settings.config["sensor"]["pcd_mean"]).unsqueeze(
                0).unsqueeze(2).unsqueeze(2).to(self.device)
            feature_std = torch.Tensor(self.settings.config["sensor"]["pcd_stds"]).unsqueeze(
                0).unsqueeze(2).unsqueeze(2).to(self.device)

            pbar = tqdm(total=len(self.val_loader))
            for i, (proj_data, input_mask, input_label, unproj_mapped_pointcloud, unproj_keep_poincloud, unproj_labels, n_points, metadata) in enumerate(dataloader):
                t_process_start = time.time()
                
                uproj_x_idx = unproj_mapped_pointcloud[0, :, 0].long().to(self.device)
                uproj_y_idx = unproj_mapped_pointcloud[0, :, 1].long().to(self.device)

                input_feature = proj_data[:, :8].to(self.device)

                orig_H = input_feature.size(2)
                orig_W = input_feature.size(3)

                proj_depth = input_feature[0, 0, ...].clone()
                proj_depth = proj_depth - proj_depth.eq(0).float()

                # padding
                h_pad = math.ceil(input_feature.size(2) / 64.0) * 64 - input_feature.size(2)
                w_pad = math.ceil(input_feature.size(3) / 64.0) * 64 - input_feature.size(3)
                # print("pad: ", h_pad, w_pad)
                padding_layer = torch.nn.ZeroPad2d(
                    (w_pad//2, w_pad-w_pad//2, h_pad//2, h_pad-h_pad//2))

                input_feature = padding_layer(input_feature)
                input_mask = input_mask.to(self.device)
                input_mask = padding_layer(input_mask)
                input_feature[:, 0:5] = (
                    input_feature[:, 0:5] - feature_mean) / feature_std * \
                    input_mask.unsqueeze(1).expand_as(input_feature[:, 0:5])
                pcd_feature = input_feature[:, 0:5]
                img_feature = input_feature[:, 5:8]

                input_label = input_label.long().to(self.device)

                # Forward
                pred_output, _, _, _ = self.model(pcd_feature, img_feature)

                pred_output = pred_output[:, :, 
                          h_pad//2 : h_pad//2 + orig_H,
                          w_pad//2 : w_pad//2 + orig_W] 

                pred_argmax = pred_output[0].argmax(dim=0)  
                input_label = input_label.squeeze(0)
                
                valid_mask = input_label > 0
                pred_valid = pred_argmax[valid_mask]                                           
                
                argmax = pred_output.argmax(dim=1)
                
                pred_valid = pred_argmax[valid_mask]
                label_valid = input_label[valid_mask]

                if self.settings.has_label:
                     self.pixel_eval.addBatch(argmax, input_label)
                     iter_miou, _ = self.pixel_eval.getIoU()

                H, W = pred_argmax.shape

                if torch.is_tensor(n_points):
                    n_valid = int(n_points.reshape(-1)[0].item())
                elif isinstance(n_points, (list, tuple)):
                    n_valid = int(n_points[0])
                else:
                    n_valid = int(n_points)

                uproj_x_idx = uproj_x_idx[:n_valid]
                uproj_y_idx = uproj_y_idx[:n_valid]
                valid_scan_points = unproj_keep_poincloud[0, :n_valid].cpu().numpy()

                uproj_x_idx = torch.clamp(uproj_x_idx, 0, H-1)
                uproj_y_idx = torch.clamp(uproj_y_idx, 0, W-1)
                if torch.is_tensor(metadata):
                    uproj_depth = metadata[0][:n_valid].to(self.device)
                else:
                    uproj_depth = proj_depth[uproj_x_idx, uproj_y_idx].to(self.device)

                if self.knn_flag:
                    # knn post process
                    unproj_argmax = self.knn_post(
                        proj_depth,
                        uproj_depth,
                        pred_argmax,
                        uproj_y_idx,
                        uproj_x_idx,
                    )
                else:
                    unproj_argmax = pred_argmax[uproj_x_idx, uproj_y_idx]

                #print('uproj_arg max shape: {}'.format(unproj_argmax.shape))    

                #------------
                if torch.isnan(unproj_argmax).any():
                    print(f"NaNs detected in sample {i}, skipping")
                    continue

                if unproj_argmax.min() < 0 or unproj_argmax.max() >= self.settings.n_classes:
                    print(f"Invalid class index in sample {i}, skipping")
                    continue
                #-------------
                
                pred_np = unproj_argmax.cpu().numpy()
                pred_np = pred_np.reshape((-1)).astype(np.int32)

                pred_np_origin = self.pv_loader.dataset.class_map_lut_inv[pred_np].astype(np.uint32)

                if self.settings.has_label:
                    sem_label, _ = self.pv_loader.dataset.loadLabelByIndex(i)
                    sem_label = self.pv_loader.dataset.class_map_lut[sem_label]

                    pred_valid = pred_argmax[valid_mask]
                    gt_valid   = input_label[valid_mask]

                    self.evaluator.addBatch(
                        pred_valid.cpu().numpy(),
                        gt_valid.cpu().numpy() if torch.is_tensor(gt_valid) else gt_valid
                    )

                seq_id, frame_id = self.pv_loader.dataset.parsePathInfoByIndex(
                    i)

                if self.settings.save_predictions:
                    pred_path = os.path.join(
                        self.prediction_path,
                        "sequences",
                        seq_id,
                        "predictions",
                    )
                    os.makedirs(pred_path, exist_ok=True)
                    pred_result_path = os.path.join(
                        pred_path, "{}.label".format(frame_id)
                    )
                    pred_np_origin.tofile(pred_result_path)

                if self.settings.save_pointcloud_copies:
                    valid_path = os.path.join(
                        self.prediction_path,
                        "sequences",
                        seq_id,
                        "velodyne",
                    )
                    os.makedirs(valid_path, exist_ok=True)
                    valid_points_path = os.path.join(
                        valid_path, "{}.bin".format(frame_id)
                    )
                    valid_scan_points.astype(np.float32).tofile(valid_points_path)

                t_proces_end = time.time()
                process_time = t_proces_end-t_process_start
                data_time = t_process_start - t_start
                t_start = time.time()
                if self.settings.has_label:
                    pbar.set_postfix({
                        "Datatime": "{:0.3f}".format(data_time),
                        "ProcessTime" : "{:0.3f}".format(process_time),
                        "meanIoU": "{:0.4f}".format(iter_miou.cpu().item())
                    })
                else:
                    pbar.set_postfix({
                        "Datatime": "{:0.3f}".format(data_time),
                        "ProcessTime" : "{:0.3f}".format(process_time)
                    })
                pbar.update(1)

                if self.settings.is_debug:
                    break
        pbar.close()
        #########################################################################################
        #########################################################################################

        print('pred_valid shape: {}'.format(pred_valid.shape))
        print('Input label shape: {}'.format(input_label.shape))


        if not self.settings.has_label:
            return
        # show results
        # get result
        m_acc, cls_acc = self.evaluator.getAcc()
        m_recall, cls_recall = self.evaluator.getRecall()
        m_iou, cls_iou = self.evaluator.getIoU()

        self.recorder.logger.info(
            "============== Point-wise Evaluation Results (3D eval) ===================")
        log_str = "Acc avg: {:.4f}, IOU avg: {:.4f}, Recall avg: {:.4f}".format(
            m_acc.item(), m_iou.item(), m_recall.item())
        self.recorder.logger.info(log_str)
        cls_eval_table = PrettyTable(
            ["ClassIdx", "class_name", "IOU", "Acc", "Recall"])
        latext_str = ""
        for i, iou in enumerate(cls_iou.cpu()):
            if i not in [0]:
                cls_eval_table.add_row([i, self.pv_loader.dataset.mapped_cls_name[i], iou.item(), cls_acc[i].cpu(
                ).item(), cls_recall[i].cpu().item()])
                latext_str += " & {:0.1f}".format(iou * 100)
        latext_str +=  " & {:0.1f}".format(m_iou.cpu().item() * 100)
        self.recorder.logger.info(cls_eval_table)
        self.recorder.logger.info("---- Latext Format String -----")
        self.recorder.logger.info(latext_str)

        conf_matrix = self.evaluator.conf_matrix.clone().cpu()
        conf_matrix[0] = 0
        conf_matrix[:, 0] = 0
        distribution_table = PrettyTable(["Class Name", "Number of points", "Percentage"])
        dist_data = conf_matrix.sum(0)
        for i in range(self.settings.n_classes):
            distribution_table.add_row([self.pv_loader.dataset.mapped_cls_name[i], dist_data[i].item(), (dist_data[i]/dist_data.sum()).item()])
        self.recorder.logger.info("---- Data Distribution -----")
        self.recorder.logger.info(distribution_table)
        # compute fwIoU
        freqw = dist_data[1:] / dist_data[1:].sum()
        freq_iou = (cls_iou[1:] * freqw).sum()
        self.recorder.logger.info("fwIoU: {}".format(freq_iou.item()))

        self.recorder.logger.info("---- confusion matrix original data -----")
        self.recorder.logger.info(conf_matrix)
        # get acc matrics
        acc_data = conf_matrix.float() / (conf_matrix.sum(1, keepdim=True).float() + 1e-8)
        table_title = [" "]
        for i in range(1, self.settings.n_classes):
            table_title.append("{}".format(
                self.pv_loader.dataset.mapped_cls_name[i]))
        acc_table = PrettyTable(table_title)
        for i in range(1, self.settings.n_classes):
            row_data = ["{}".format(
                self.pv_loader.dataset.mapped_cls_name[i])]
            for j in range(1, self.settings.n_classes):
                row_data.append("{:0.1f}".format(acc_data[i, j]*100))
            acc_table.add_row(row_data)
        self.recorder.logger.info("---- ACC matrix ----------------")
        self.recorder.logger.info(acc_table)

        # get recall matrics
        recall_data = conf_matrix.float() / (conf_matrix.sum(0, keepdim=True).float()+1e-8)
        table_title = [" "]
        for i in range(1, self.settings.n_classes):
            table_title.append("{}".format(
                self.pv_loader.dataset.mapped_cls_name[i]))
        recall_table = PrettyTable(table_title)
        for i in range(1, self.settings.n_classes):
            row_data = ["{}".format(
                self.pv_loader.dataset.mapped_cls_name[i])]
            for j in range(1, self.settings.n_classes):
                row_data.append("{:0.1f}".format(recall_data[i, j]*100))
            recall_table.add_row(row_data)
        self.recorder.logger.info("---- Recall matrix ----------------")
        self.recorder.logger.info(recall_table)

        self.recorder.logger.info(
            "============== Pixel-wise Evaluation Results (2D eval) ===================")
        m_pacc, cls_pacc = self.pixel_eval.getAcc()
        m_precall, cls_precall = self.pixel_eval.getRecall()
        m_piou, cls_piou = self.pixel_eval.getIoU()

        log_str = "Pixel Acc avg: {:.4f}, IOU avg: {:.4f}, Recall avg: {:.4f}".format(
            m_pacc.item(), m_piou.item(), m_precall.item())
        self.recorder.logger.info(log_str)

        cls_eval_table = PrettyTable(
            ["ClassIdx", "class_name", "IOU", "Acc", "Recall"])
        latext_str = ""
        for i, iou in enumerate(cls_piou.cpu()):
            if i not in [0]:
                cls_eval_table.add_row([i, self.pv_loader.dataset.mapped_cls_name[i], iou.item(), cls_pacc[i].cpu(
                ).item(), cls_precall[i].cpu().item()])
                latext_str += " & {:0.1f}".format(iou * 100)
        latext_str += " & {:0.1f}".format(m_piou.cpu().item() * 100)
        self.recorder.logger.info(cls_eval_table)
        self.recorder.logger.info("---- Latext Format String -----")
        self.recorder.logger.info(latext_str)

        conf_matrix = self.pixel_eval.conf_matrix.clone().cpu()
        conf_matrix[0] = 0
        conf_matrix[:, 0] = 0
        distribution_table = PrettyTable(["Class Name", "Number of points"])
        dist_data = conf_matrix.sum(0)
        for i in range(self.settings.n_classes):
            distribution_table.add_row([self.pv_loader.dataset.mapped_cls_name[i], dist_data[i].item()])
        self.recorder.logger.info("---- Data Distribution -----")
        self.recorder.logger.info(distribution_table)


        self.recorder.logger.info("---- confusion matrix original data -----")
        self.recorder.logger.info(conf_matrix)
        # get acc matrics
        acc_data = conf_matrix.float() / (conf_matrix.sum(1, keepdim=True).float() + 1e-8)
        table_title = [" "]
        for i in range(1, self.settings.n_classes):
            table_title.append("{}".format(
                self.pv_loader.dataset.mapped_cls_name[i]))
        acc_table = PrettyTable(table_title)
        for i in range(1, self.settings.n_classes):
            row_data = ["{}".format(
                self.pv_loader.dataset.mapped_cls_name[i])]
            for j in range(1, self.settings.n_classes):
                row_data.append("{:0.1f}".format(acc_data[i, j]*100))
            acc_table.add_row(row_data)
        self.recorder.logger.info("---- ACC matrix ----------------")
        self.recorder.logger.info(acc_table)

        # get recall matrics
        recall_data = conf_matrix.float() / (conf_matrix.sum(0, keepdim=True).float()+1e-8)
        table_title = [" "]
        for i in range(1, self.settings.n_classes):
            table_title.append("{}".format(
                self.pv_loader.dataset.mapped_cls_name[i]))
        recall_table = PrettyTable(table_title)
        for i in range(1, self.settings.n_classes):
            row_data = ["{}".format(
                self.pv_loader.dataset.mapped_cls_name[i])]
            for j in range(1, self.settings.n_classes):
                row_data.append("{:0.1f}".format(recall_data[i, j]*100))
            recall_table.add_row(row_data)
        self.recorder.logger.info("---- Recall matrix ----------------")
        self.recorder.logger.info(recall_table)


class Experiment(object):
    def __init__(self, settings: Option):
        self.settings = settings
        # init gpu
        os.environ["CUDA_VISIBLE_DEVICES"] = self.settings.gpu
        self.settings.check_path()
        # set random seed
        torch.manual_seed(self.settings.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.settings.seed)
            torch.cuda.set_device(0)
            torch.backends.cudnn.benchmark = True
        self.recorder = pc_processor.checkpoint.Recorder(
            self.settings, self.settings.save_path, use_tensorboard=False, inference=True)
        # init model
        self.model = self._initModel()

        # load checkpoint
        self._loadCheckpoint()

        # init inference
        self.inference = Inference(self.settings, self.model, self.recorder)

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
        return model

    def _loadCheckpoint(self):
        if self.settings.pretrained_model is not None:
            if not os.path.isfile(self.settings.pretrained_model):
                raise FileNotFoundError("pretrained model not found: {}".format(
                    self.settings.pretrained_model))
            state_dict = torch.load(
                self.settings.pretrained_model, map_location="cpu")
            self.model.load_state_dict(state_dict["model"], strict=False)
            if self.recorder is not None:
                self.recorder.logger.info(
                    "loading pretrained weight from: {}".format(self.settings.pretrained_model))

    def run(self):
        t_start = time.time()
        self.inference.run()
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
