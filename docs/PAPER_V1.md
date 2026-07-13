# SGMD paper-v1 reference

`paper_v1` identifies the checkpoint selected after the controlled descriptor
experiments. It is the epoch-index 109 checkpoint from the final joint phase.
Later spatial-bin, hard-negative, and triplet experiments did not exceed its
validation Spatial Recall@10 of `0.0471`.

## Frozen files

- `configs/paper/paper_v1.yaml`: complete 0-109 training contract.
- `configs/paper/paper_v1_resume_epoch100.yaml`: historical 100-109
  continuation from the selected epoch-99 checkpoint.
- `artifacts/paper_v1_manifest.json`: checkpoint hashes, dimensions, lineage,
  selection criterion, and compatibility status.

These files are immutable references. Ablations must copy the configuration to
a new filename and assign a new `config_id`.

## Verify without training

```bash
python tools/verify_paper_v1.py
```

For a public clone without local checkpoints:

```bash
python tools/verify_paper_v1.py --skip-checkpoints
```

## Historical continuation

The selected final run resumed from epoch index 99 and executed epochs
100 through 109. After SGMD training compatibility is completed, the manual
command will be:

```bash
export SEMANTICKITTI_ROOT=/absolute/path/to/sequences
export SGMD_OUTPUT_ROOT=/absolute/path/to/sgmd_experiments
export SGMD_PAPER_V1_START_CHECKPOINT=/absolute/path/to/epoch99/checkpoint.pth
bash scripts/bash/train.sh configs/paper/paper_v1_resume_epoch100.yaml
```

## Manual phase-by-phase reproduction

The complete clean reproduction starts at epoch 0 with `paper_v1.yaml`. Stop
after a phase without changing the frozen YAML:

```bash
export SEMANTICKITTI_ROOT=/absolute/path/to/sequences
export SGMD_OUTPUT_ROOT=/absolute/path/to/sgmd_experiments
export SGMD_STOP_AFTER_PHASE=1
bash scripts/bash/train.sh configs/paper/paper_v1.yaml
```

To continue, point to the latest checkpoint from the completed phase and
select the next stopping boundary:

```bash
export SGMD_RESUME_CHECKPOINT=/absolute/path/to/checkpoint_latest.pth
export SGMD_STOP_AFTER_PHASE=2
bash scripts/bash/train.sh configs/paper/paper_v1.yaml
```

Repeat this procedure for phases 3, 4, and 5. `resume_in_place: true` keeps all
phase folders under the same run. Each phase boundary forces validation before
the atomic latest/previous checkpoints are written.

Unset `SGMD_STOP_AFTER_PHASE` to continue through every remaining phase:

```bash
unset SGMD_STOP_AFTER_PHASE
```

The descriptor memory is checkpointed during phases 4 and 5. It is reset once
when entering phase 5 to reproduce the historical epoch-99 to epoch-100
boundary, but it is retained when resuming an interruption within phase 5.

## Validation status

- Spatial multi-positive InfoNCE and memory-bank CPU test: passed.
- Strict loading of the selected epoch-109 checkpoint: passed.
- Phase-1 stop and phase-2 resume: passed.
- Clean five-phase SemanticKITTI GPU smoke test: passed.
- Full 110-epoch clean reproduction: completed locally on 2026-07-12.

No automated training is started by the verification tool.

## Clean reproduction artifacts

The completed local five-phase reproduction is recorded in:

- `artifacts/paper_v1_clean_reproduction_manifest.json`;
- `artifacts/paper_v1_environment_lock.json`.

The manifest identifies the selected phase-5 descriptor checkpoint, the final
training checkpoint, SHA-256 checksums, raw metric CSV files, the complete log
location, and a compact expected-output block for epoch index 109. Large
checkpoints and logs are intentionally referenced by path and hash instead of
being committed to Git.

Publication metadata is intentionally unresolved until the article is submitted
or accepted; see `docs/PUBLICATION_METADATA_TODO.md`.
