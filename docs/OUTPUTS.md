# Output contracts

## Training run

```text
<SGMD_OUTPUT_ROOT>/runs/<run_id>/
|-- log/
|   `-- console.log
|-- phases/
|   |-- phase_01_fusion/
|   |-- phase_02_refinement/
|   |-- phase_03_segmentation_joint/
|   |-- phase_04_descriptor/
|   `-- phase_05_full_joint/
`-- events.out.tfevents...              # Optional
```

Each phase directory follows this contract:

```text
phase_<ID>_<name>/
|-- checkpoint/                         # Optional
|   |-- checkpoint_latest.pth
|   |-- checkpoint_previous.pth
|   |-- phase4_descriptor_checkpoint.pth
|   `-- best_<metric>_model.pth
|-- validation_metrics.jsonl
|-- features/                           # Optional or lightweight CSV files
`-- images/                             # Optional
```

When qualitative image storage is enabled for a phase, `images/` contains:

```text
images/
|-- RGB_Image/
|-- Ground_Truth/
|-- LiDAR_Projection/
|-- Fusion_Prediction/
|-- RGB_Prediction/
`-- Refine_Prediction/                  # Phases 2-3
```

`checkpoint_latest.pth` is written through a temporary file and atomically
replaced after serialization succeeds. The former latest checkpoint is
retained as `checkpoint_previous.pth` and is loaded automatically when the
latest checkpoint cannot be read.

Every resumable checkpoint contains the multimodal model, SPVCNN refinement
module, SGMD head, all optimizer states, epoch, active phase, best phase
metrics, phase schedule, seed, run path, and configuration snapshot.

`save_batch_features` additionally writes batch snapshots and per-epoch `.pt`
loss summaries under `features/`. Qualitative PNG output is sampled only from
the configured phases and epoch interval. TensorBoard image output remains
disabled by default.

## Segmentation inference

```text
<SGMD_OUTPUT_ROOT>/evaluation/semantickitti/sequence_<ID>/
|-- log/
|   `-- console.log
`-- preds/sequences/<ID>/
    |-- predictions/                    # Optional .label files
    `-- velodyne/                       # Optional filtered .bin copies
```

Point-cloud copies are disabled by default. Enable them when prediction
visualization requires a point set that exactly matches the generated labels.

## Descriptor artifact

`descriptors.pt` is a versioned dictionary:

```text
schema_version
sequence_id
descriptors    # [N, 256], L2-normalized
frame_ids      # [N]
poses          # [N, 4, 4]
metadata
```

## Retrieval evaluation

```text
retrieval/
|-- metrics.json
|-- per_query.csv
|-- candidates.csv
`-- recall_at_k.png
```

`metrics.json` includes spatial Recall@K, MRR, eligible-query counts, and the
90th percentile of the best spatial error among the Top-K candidates. The
`representation` field records whether the evaluation used frames or temporal
submaps. Submap output also records its window, stride, and pooling policy.
