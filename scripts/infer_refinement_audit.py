#!/usr/bin/env python3
import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

os.environ.setdefault('PC_PROCESSOR_MINIMAL_IMPORT', '1')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import yaml
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from tqdm import tqdm
from torchsparse import SparseTensor

import pc_processor
from pc_processor.PointRefine.spvcnn import SPVCNN
from tasks.SGMD_eval.option import Option


def build_sparse_inputs(lidar_pred, lidar_feat, mapped_pc, keep_pc, labels, n_points, device):
    all_coords, all_feats, all_labels, all_inverse = [], [], [], []
    all_fusion_preds, all_fusion_logits, all_xyz = [], [], []
    base_idx = 0
    B, C, H, W = lidar_feat.shape

    for b in range(B):
        N = n_points[b].item() if torch.is_tensor(n_points[b]) else int(n_points[b])
        if N == 0:
            continue

        px = mapped_pc[b, :N, 0].long().clamp(0, H - 1).to(device)
        py = mapped_pc[b, :N, 1].long().clamp(0, W - 1).to(device)

        feat_pts = lidar_feat[b][:, px, py].permute(1, 0)
        fusion_pts = lidar_pred[b][:, px, py].permute(1, 0)
        feat_pts = F.normalize(feat_pts, p=2, dim=1)

        xyz = keep_pc[b, :N, :3].to(device)
        labels_b = labels[b, :N].long().to(device)

        voxel_size = 0.06
        coords = torch.floor(xyz / voxel_size).int()
        coords -= coords.min(0, keepdim=True)[0]
        coords_unique, inverse = torch.unique(coords, return_inverse=True, dim=0)
        inverse = inverse.to(device)
        num_vox = coords_unique.shape[0]

        counts = torch.zeros(num_vox, device=device)
        counts.index_add_(0, inverse, torch.ones_like(feat_pts[:, 0]))

        feats_unique = torch.zeros((num_vox, C), device=device)
        feats_unique.index_add_(0, inverse, feat_pts)
        feats_unique = feats_unique / counts.unsqueeze(1).clamp(min=1)

        num_classes = fusion_pts.shape[1]
        fusion_logits_unique = torch.zeros((num_vox, num_classes), device=device)
        fusion_logits_unique.index_add_(0, inverse, fusion_pts)
        fusion_logits_unique = fusion_logits_unique / counts.unsqueeze(1).clamp(min=1)
        fusion_pred_pts = fusion_pts.argmax(dim=1)

        xyz_unique = torch.zeros((num_vox, 3), device=device)
        xyz_unique.index_add_(0, inverse, xyz)
        xyz_unique = xyz_unique / counts.unsqueeze(1).clamp(min=1)

        batch_col = torch.full((num_vox, 1), b, dtype=torch.int, device=device)
        coords_unique = torch.cat([batch_col, coords_unique.to(device)], dim=1)

        all_coords.append(coords_unique)
        all_feats.append(feats_unique)
        all_labels.append(labels_b)
        all_inverse.append(inverse + base_idx)
        all_fusion_preds.append(fusion_pred_pts)
        all_fusion_logits.append(fusion_logits_unique)
        all_xyz.append(xyz_unique)
        base_idx += num_vox

    return (
        torch.cat(all_coords),
        torch.cat(all_feats),
        torch.cat(all_labels),
        torch.cat(all_inverse),
        torch.cat(all_fusion_preds),
        torch.cat(all_fusion_logits),
        torch.cat(all_xyz),
    )


def color_lookup(labels, color_map):
    colors = np.zeros((labels.shape[0], 3), dtype=np.float32)
    for idx, label in enumerate(labels.astype(int)):
        bgr = color_map.get(label, [0, 0, 0])
        colors[idx] = np.array(bgr[::-1], dtype=np.float32) / 255.0
    return colors


def _axis_values(xyz):
    # Publication audit view: horizontal axis is LiDAR/camera Y and vertical axis is Z.
    return xyz[:, 1], xyz[:, 2]


def scatter_panel(ax, xyz, labels, color_map, title, point_size):
    x_axis, z_axis = _axis_values(xyz)
    colors = color_lookup(labels, color_map)
    ax.scatter(
        x_axis,
        z_axis,
        c=colors,
        s=point_size,
        linewidths=0,
        alpha=0.98,
        rasterized=True,
    )
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_aspect('auto')
    ax.set_xlabel('Y axis (m)', fontsize=9)
    ax.set_ylabel('Z axis (m)', fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(True, linestyle=':', linewidth=0.45, alpha=0.35)
    ax.set_facecolor('#f7f7f7')


def _set_common_yz_limits(axes, xyz):
    y_axis, z_axis = _axis_values(xyz)
    y_min, y_max = np.percentile(y_axis, [0.5, 99.5])
    z_min, z_max = np.percentile(z_axis, [0.5, 99.5])
    y_pad = max(1.0, 0.04 * (y_max - y_min))
    z_pad = max(0.5, 0.08 * (z_max - z_min))
    for ax in axes:
        ax.set_xlim(y_min - y_pad, y_max + y_pad)
        ax.set_ylim(z_min - z_pad, z_max + z_pad)



def _filter_valid_points(xyz, gt, fusion, refine, max_points=90000):
    valid = gt > 0
    xyz = xyz[valid]
    gt = gt[valid]
    fusion = fusion[valid]
    refine = refine[valid]
    if xyz.shape[0] > max_points:
        rng = np.random.default_rng(7)
        keep = np.sort(rng.choice(xyz.shape[0], size=max_points, replace=False))
        xyz, gt, fusion, refine = xyz[keep], gt[keep], fusion[keep], refine[keep]
    return xyz, gt, fusion, refine


def _style_publication_axis(ax):
    # Y-Z uses an adaptive visual aspect because the vertical Z range is much
    # smaller than the lateral Y range; equal metric scaling makes the scene
    # unreadably flat for publication.
    ax.set_aspect('auto')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel('Y axis')
    ax.set_ylabel('Z axis')
    ax.set_facecolor('#f7f8fa')
    for spine in ax.spines.values():
        spine.set_color('#d0d7de')
        spine.set_linewidth(0.8)


def _change_categories(gt, fusion, refine):
    changed = fusion != refine
    corrected = changed & (fusion != gt) & (refine == gt)
    introduced_error = changed & (fusion == gt) & (refine != gt)
    changed_still_wrong = changed & (fusion != gt) & (refine != gt)
    unchanged_wrong = (~changed) & (fusion != gt)
    unchanged_correct = (~changed) & (fusion == gt)
    return corrected, introduced_error, changed_still_wrong, unchanged_wrong, unchanged_correct


def _plot_semantic_points(ax, xyz, labels, color_map, title, point_size=1.05, alpha=0.98):
    y_axis, z_axis = _axis_values(xyz)
    ax.scatter(
        y_axis,
        z_axis,
        c=color_lookup(labels, color_map),
        s=point_size,
        linewidths=0,
        alpha=alpha,
        rasterized=True,
    )
    ax.set_title(title, fontsize=12, fontweight='bold')
    _style_publication_axis(ax)


def _plot_contribution_points(ax, xyz, gt, fusion, refine, title):
    y_axis, z_axis = _axis_values(xyz)
    corrected, introduced, still_wrong, unchanged_wrong, unchanged_correct = _change_categories(gt, fusion, refine)
    layers = [
        (unchanged_correct, '#b8b8b8', 0.45, 0.65),
        (unchanged_wrong, '#ffd166', 1.25, 0.95),
        (still_wrong, '#fb923c', 1.55, 0.98),
        (introduced, '#dc2626', 1.75, 0.98),
        (corrected, '#16a34a', 1.75, 0.98),
    ]
    for mask, color, size, alpha in layers:
        if np.any(mask):
            ax.scatter(
                y_axis[mask],
                z_axis[mask],
                c=color,
                s=size,
                linewidths=0,
                alpha=alpha,
                rasterized=True,
            )
    ax.set_title(title, fontsize=12, fontweight='bold')
    _style_publication_axis(ax)


def _apply_common_limits_to_grid(axes, records):
    yz = []
    for rec in records:
        yz.append(np.column_stack(_axis_values(rec['xyz'])))
    yz = np.concatenate(yz, axis=0)
    y_min, y_max = np.percentile(yz[:, 0], [0.5, 99.5])
    z_min, z_max = np.percentile(yz[:, 1], [0.5, 99.5])
    y_pad = max(1.0, 0.04 * (y_max - y_min))
    z_pad = max(0.5, 0.08 * (z_max - z_min))
    for ax in axes.ravel():
        ax.set_xlim(y_min - y_pad, y_max + y_pad)
        ax.set_ylim(z_min - z_pad, z_max + z_pad)


def save_publication_bev_grid(records, color_map, out_path):
    if not records:
        return
    nrows = len(records)
    fig, axes = plt.subplots(nrows, 3, figsize=(16, 4.0 * nrows), constrained_layout=False)
    if nrows == 1:
        axes = np.expand_dims(axes, axis=0)
    for row, rec in enumerate(records):
        _plot_semantic_points(axes[row, 0], rec['xyz'], rec['gt'], color_map, 'GT all points')
        _plot_semantic_points(axes[row, 1], rec['xyz'], rec['refine'], color_map, 'Refinement points')
        _plot_contribution_points(axes[row, 2], rec['xyz'], rec['gt'], rec['fusion'], rec['refine'], 'Refinement contribution')
        axes[row, 0].text(
            -0.055,
            0.5,
            f"Seq 08\nFrame {rec['frame_id']:06d}",
            transform=axes[row, 0].transAxes,
            ha='right',
            va='center',
            fontsize=11,
        )
        corrected, introduced, _, _, _ = _change_categories(rec['gt'], rec['fusion'], rec['refine'])
        info = (
            f"delta Acc {rec['refine_acc'] - rec['fusion_acc']:+.3f}\n"
            f"corrected {corrected.mean() * 100.0:.1f}%\n"
            f"degraded {introduced.mean() * 100.0:.1f}%"
        )
        axes[row, 2].text(
            0.02,
            0.05,
            info,
            transform=axes[row, 2].transAxes,
            ha='left',
            va='bottom',
            fontsize=9,
            bbox=dict(facecolor='white', alpha=0.92, edgecolor='#d0d7de', boxstyle='round,pad=0.25'),
        )
    _apply_common_limits_to_grid(axes, records)
    legend_handles = [
        Line2D([0], [0], marker='o', color='w', label='Corrected', markerfacecolor='#16a34a', markersize=7),
        Line2D([0], [0], marker='o', color='w', label='Introduced error', markerfacecolor='#dc2626', markersize=7),
        Line2D([0], [0], marker='o', color='w', label='Changed, still wrong', markerfacecolor='#fb923c', markersize=7),
        Line2D([0], [0], marker='o', color='w', label='Unchanged wrong', markerfacecolor='#ffd166', markersize=7),
        Line2D([0], [0], marker='o', color='w', label='Unchanged correct', markerfacecolor='#b8b8b8', markersize=7),
    ]
    fig.legend(handles=legend_handles, loc='lower center', ncol=5, fontsize=10, frameon=False)
    fig.suptitle('Y-Z point-level interpretation of the 3D refinement module', fontsize=17, fontweight='bold', y=0.985)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.92, bottom=0.085, wspace=0.12, hspace=0.26)
    fig.savefig(out_path, dpi=260)
    plt.close(fig)

def save_bev(frame_id, xyz, gt, fusion, refine, color_map, class_names, out_path, max_points=90000):
    xyz, gt, fusion, refine = _filter_valid_points(xyz, gt, fusion, refine, max_points=max_points)

    changed = fusion != refine
    change_labels = np.where(changed, refine, 0).astype(np.int32)

    fig, axes = plt.subplots(1, 4, figsize=(22, 5.8), constrained_layout=True)
    scatter_panel(axes[0], xyz, gt, color_map, f'GT - frame {frame_id}', 1.35)
    scatter_panel(axes[1], xyz, fusion, color_map, 'Fusion prediction', 1.35)
    scatter_panel(axes[2], xyz, refine, color_map, '3D refinement', 1.35)

    # The change panel uses neutral context plus saturated changed points so the
    # refinement contribution is readable without losing the scene geometry.
    y_axis, z_axis = _axis_values(xyz)
    axes[3].scatter(
        y_axis[~changed],
        z_axis[~changed],
        c='#cfcfcf',
        s=0.55,
        linewidths=0,
        alpha=0.35,
        rasterized=True,
    )
    if changed.any():
        axes[3].scatter(
            y_axis[changed],
            z_axis[changed],
            c=color_lookup(refine[changed], color_map),
            s=2.0,
            linewidths=0,
            alpha=0.98,
            rasterized=True,
        )
    axes[3].set_title('Changed by refinement', fontsize=11, fontweight='bold')
    axes[3].set_xlabel('Y axis (m)', fontsize=9)
    axes[3].set_ylabel('Z axis (m)', fontsize=9)
    axes[3].tick_params(labelsize=8)
    axes[3].grid(True, linestyle=':', linewidth=0.45, alpha=0.35)
    axes[3].set_facecolor('#f7f7f7')

    _set_common_yz_limits(axes, xyz)

    info = (
        f'points: {xyz.shape[0]}\n'
        f'changed: {changed.mean() * 100.0:.2f}%\n'
        f'fusion acc: {(fusion == gt).mean() * 100.0:.2f}%\n'
        f'refine acc: {(refine == gt).mean() * 100.0:.2f}%'
    )
    axes[3].text(
        0.02,
        0.98,
        info,
        transform=axes[3].transAxes,
        va='top',
        ha='left',
        fontsize=9,
        bbox=dict(facecolor='white', alpha=0.9, edgecolor='0.65'),
    )

    legend_classes = []
    present_labels = sorted(set(gt.tolist()) | set(fusion.tolist()) | set(refine.tolist()))
    for label in present_labels:
        if label <= 0 or label not in color_map:
            continue
        rgb = np.array(color_map[label][::-1], dtype=np.float32) / 255.0
        legend_classes.append(
            Line2D(
                [0],
                [0],
                marker='o',
                color='w',
                label=class_names.get(label, str(label)),
                markerfacecolor=rgb,
                markersize=6,
            )
        )
        if len(legend_classes) >= 14:
            break
    fig.legend(handles=legend_classes, loc='lower center', ncol=7, fontsize=8)
    fig.suptitle('3D Semantic Refinement Audit (Y-Z view)', fontsize=14, fontweight='bold')
    fig.savefig(out_path, dpi=240)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description='Run SGMD fusion/refinement 3D audit on SemanticKITTI.')
    parser.add_argument('config', help='Segmentation evaluation YAML.')
    parser.add_argument('--checkpoint', required=True, help='Checkpoint with model and refine_module states.')
    parser.add_argument('--output-dir', required=True, help='Output directory for audit artifacts.')
    parser.add_argument('--every-n', type=int, default=100)
    parser.add_argument('--max-frames', type=int, default=20)
    parser.add_argument('--save-labels', action='store_true')
    parser.add_argument('--limit-frames', type=int, default=0, help='Optional debugging limit; 0 processes the full sequence.')
    parser.add_argument('--sample-only', action='store_true', help='Process only the frames selected by every-n/max-frames for visual audit.')
    parser.add_argument('--frames', default='', help='Comma-separated frame ids to process/save exactly, e.g. 0,1628,4070.')
    parser.add_argument('--publication-grid', action='store_true', help='Save a combined publication-style Y-Z BEV figure from the selected visual frames.')
    args = parser.parse_args()
    target_frames = {int(v) for v in args.frames.split(',') if v.strip()}

    settings = Option(os.path.abspath(args.config))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.environ['CUDA_VISIBLE_DEVICES'] = settings.gpu
    torch.manual_seed(settings.seed)
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        torch.cuda.manual_seed(settings.seed)
        torch.backends.cudnn.benchmark = True

    model = pc_processor.models.MultiModalPerceptionNet(
        pcd_channels=5,
        img_channels=3,
        nclasses=settings.n_classes,
        base_channels=settings.base_channels,
        image_backbone=settings.img_backbone,
        imagenet_pretrained=settings.imagenet_pretrained,
        fusion_module=settings.fusion_module,
    ).to(device)
    refine_module = SPVCNN(num_classes=settings.n_classes, cr=1.0, pres=0.05, vres=0.05).to(device)

    state = torch.load(args.checkpoint, map_location='cpu')
    model.load_state_dict(state['model'], strict=False)
    refine_key = 'refine_module' if 'refine_module' in state else 'refine_model'
    if refine_key not in state:
        raise KeyError('Checkpoint does not contain refine_module/refine_model weights')
    refine_module.load_state_dict(state[refine_key], strict=False)
    model.eval()
    refine_module.eval()

    dataset = pc_processor.dataset.semantic_kitti.SemanticKitti(
        root=settings.data_root,
        sequences=[settings.sequence],
        config_path=settings.dataset_config_path,
        has_label=True,
        has_image=True,
    )
    loader_ds = pc_processor.dataset.semanticKITTI_refine_PerspectiveViewLoader(
        dataset=dataset,
        config=settings.config,
        is_train=False,
        return_uproj=True,
    )
    loader = torch.utils.data.DataLoader(loader_ds, batch_size=1, num_workers=settings.n_threads, shuffle=False, drop_last=False)

    metric_fusion = pc_processor.metrics.IOUEval(settings.n_classes, device=torch.device('cpu'), ignore=[0])
    metric_refine = pc_processor.metrics.IOUEval(settings.n_classes, device=torch.device('cpu'), ignore=[0])

    out_dir = Path(args.output_dir)
    bev_dir = out_dir / 'bev'
    npz_dir = out_dir / 'npz'
    label_dir = out_dir / 'labels'
    bev_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(parents=True, exist_ok=True)
    if args.save_labels:
        (label_dir / 'fusion').mkdir(parents=True, exist_ok=True)
        (label_dir / 'refine').mkdir(parents=True, exist_ok=True)
        (label_dir / 'gt').mkdir(parents=True, exist_ok=True)

    sk_yaml = yaml.safe_load(open(settings.dataset_config_path, 'r'))
    color_map = {int(k): v for k, v in sk_yaml['color_map'].items()}
    class_names = {int(k): v for k, v in dataset.mapped_cls_name.items()} if isinstance(dataset.mapped_cls_name, dict) else {i: v for i, v in enumerate(dataset.mapped_cls_name)}

    feature_mean = torch.tensor(settings.config['sensor']['pcd_mean'], device=device).unsqueeze(0).unsqueeze(2).unsqueeze(2)
    feature_std = torch.tensor(settings.config['sensor']['pcd_stds'], device=device).unsqueeze(0).unsqueeze(2).unsqueeze(2)

    saved = 0
    frame_rows = []
    publication_records = []
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader, total=len(loader))):
            if args.limit_frames and batch_idx >= args.limit_frames:
                break
            if target_frames:
                if batch_idx not in target_frames:
                    if batch_idx > max(target_frames):
                        break
                    continue
            elif args.sample_only and (batch_idx % args.every_n != 0 or saved >= args.max_frames):
                if saved >= args.max_frames:
                    break
                continue
            input_feature, input_mask, input_label, mapped_pc, keep_pc, unproj_labels, n_points, metadata = batch
            input_feature = input_feature.to(device)
            input_mask = input_mask.to(device)
            h_pad = int(np.ceil(input_feature.size(2) / 64.0) * 64 - input_feature.size(2))
            w_pad = int(np.ceil(input_feature.size(3) / 64.0) * 64 - input_feature.size(3))
            padding_layer = torch.nn.ZeroPad2d((w_pad // 2, w_pad - w_pad // 2, h_pad // 2, h_pad - h_pad // 2))
            input_feature = padding_layer(input_feature)
            input_mask = padding_layer(input_mask)
            input_feature[:, 0:5] = (input_feature[:, 0:5] - feature_mean) / feature_std * input_mask.unsqueeze(1).expand_as(input_feature[:, 0:5])
            pcd_feature = input_feature[:, 0:5]
            img_feature = input_feature[:, 5:8]

            lidar_pred, lidar_last_feature, _, _ = model(pcd_feature, img_feature)
            coords, feats, labels_pts, inverse, fusion_pred_pts, fusion_logits, xyz_unique = build_sparse_inputs(
                lidar_pred, lidar_last_feature, mapped_pc, keep_pc, unproj_labels, n_points, device
            )
            sparse_inputs = SparseTensor(coords=coords, feats=feats)
            refine_vox = refine_module(sparse_inputs).float()
            refine_logits = refine_vox[inverse]
            refine_pred = refine_logits.argmax(dim=1)

            metric_fusion.addBatch(fusion_pred_pts.unsqueeze(0), labels_pts.unsqueeze(0))
            metric_refine.addBatch(refine_pred.unsqueeze(0), labels_pts.unsqueeze(0))

            xyz_pts = keep_pc[0, :int(n_points[0].item() if torch.is_tensor(n_points[0]) else n_points[0]), :3].cpu().numpy()
            gt_np = labels_pts.cpu().numpy().astype(np.int32)
            fusion_np = fusion_pred_pts.cpu().numpy().astype(np.int32)
            refine_np = refine_pred.cpu().numpy().astype(np.int32)

            frame_id = int(metadata['frame_id'][0].item()) if isinstance(metadata, dict) else batch_idx
            frame_rows.append({
                'frame_id': frame_id,
                'points': int(gt_np.shape[0]),
                'fusion_acc': float((fusion_np == gt_np).mean()),
                'refine_acc': float((refine_np == gt_np).mean()),
                'changed_ratio': float((fusion_np != refine_np).mean()),
            })

            if args.save_labels:
                gt_np.astype(np.uint32).tofile(label_dir / 'gt' / f'{frame_id:06d}.label')
                fusion_np.astype(np.uint32).tofile(label_dir / 'fusion' / f'{frame_id:06d}.label')
                refine_np.astype(np.uint32).tofile(label_dir / 'refine' / f'{frame_id:06d}.label')

            should_save_visual = batch_idx in target_frames if target_frames else (saved < args.max_frames and batch_idx % args.every_n == 0)
            if should_save_visual:
                xyz_vis, gt_vis, fusion_vis, refine_vis = _filter_valid_points(xyz_pts, gt_np, fusion_np, refine_np)
                np.savez_compressed(npz_dir / f'{frame_id:06d}.npz', xyz=xyz_pts, gt=gt_np, fusion=fusion_np, refine=refine_np)
                save_bev(frame_id, xyz_pts, gt_np, fusion_np, refine_np, color_map, class_names, bev_dir / f'{frame_id:06d}_bev_audit.png')
                publication_records.append({
                    'frame_id': frame_id,
                    'xyz': xyz_vis,
                    'gt': gt_vis,
                    'fusion': fusion_vis,
                    'refine': refine_vis,
                    'fusion_acc': float((fusion_vis == gt_vis).mean()),
                    'refine_acc': float((refine_vis == gt_vis).mean()),
                })
                saved += 1
                if target_frames and saved >= len(target_frames):
                    break

    if args.publication_grid and publication_records:
        publication_records.sort(key=lambda item: item['frame_id'])
        save_publication_bev_grid(publication_records, color_map, out_dir / 'joint_phase_seq08_refinement_bev_scatter_yz.png')

    fusion_iou, _ = metric_fusion.getIoU()
    fusion_acc, _ = metric_fusion.getAcc()
    fusion_recall, _ = metric_fusion.getRecall()
    refine_iou, _ = metric_refine.getIoU()
    refine_acc, _ = metric_refine.getAcc()
    refine_recall, _ = metric_refine.getRecall()

    summary = {
        'checkpoint': args.checkpoint,
        'sequence': settings.sequence,
        'frames': len(frame_rows),
        'visual_frames': saved,
        'fusion': {'miou': float(fusion_iou), 'acc': float(fusion_acc), 'recall': float(fusion_recall)},
        'refinement': {'miou': float(refine_iou), 'acc': float(refine_acc), 'recall': float(refine_recall)},
        'mean_changed_ratio': float(np.mean([r['changed_ratio'] for r in frame_rows])) if frame_rows else 0.0,
    }
    import json, csv
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    with open(out_dir / 'per_frame.csv', 'w', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=['frame_id', 'points', 'fusion_acc', 'refine_acc', 'changed_ratio'])
        writer.writeheader()
        writer.writerows(frame_rows)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
