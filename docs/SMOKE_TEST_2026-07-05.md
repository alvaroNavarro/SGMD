# Five-phase SemanticKITTI GPU smoke test

Date: 2026-07-05

Scope: one training batch and one validation batch in each SGMD phase. This
test validates execution and artifact contracts; its metric values do not
measure model quality.

## Final result

| Phase | Smoke epoch | Train | Validation | Checkpoint | Descriptor memory |
|---|---:|---|---|---|---:|
| Fusion | 0 | Passed | Passed | Passed | 0 |
| Refinement | 1 | Passed | Passed | Passed | 0 |
| Segmentation joint | 2 | Passed | Passed | Passed | 0 |
| Descriptor | 3 | Passed | Passed | Passed | 4 |
| Full joint | 4 | Passed | Passed | Passed | 4 |

Final run:

```text
/mnt/d/Alvaro_workspace/experiments/SGMD_smoke_groupnorm_20260705/
```

Verification:

```bash
python tools/verify_five_phase_smoke.py /path/to/smoke/run
```

## Resume validation

A separate smoke run stopped cleanly after phase 1 and resumed from
`phase_01_fusion/checkpoint/checkpoint_latest.pth`. Phases 2 and 3 completed
from the resumed state. Phases 4 and 5 were also resumed independently while
fixing issues found by the smoke audit.

## Issues found and corrected

1. Removed the undefined `self.metrics` call in phase 2.
2. Corrected validation voxelization unpacking from six to seven outputs.
3. Enabled descriptor/refinement construction in phase 5.
4. Initialized the contrastive-loss meter.
5. Aligned phase-5 fusion IoU with range-view prediction and ground truth.
6. Added the missing phase-5 batch logger.
7. Restored spatial multi-positive InfoNCE, exclusion masks, and memory bank.
8. Added SemanticKITTI sequence, frame, and pose metadata.
9. Restored GroupNorm required by the selected paper checkpoint.
10. Added atomic memory-bank checkpoint and phase-safe resume.
11. Added controlled memory reset at the historical phase-5 boundary.

## Interpretation

The runtime is ready for the manual phase-by-phase paper-v1 reproduction.
Passing this smoke test does not replace the full 110-epoch experiment or its
final segmentation and retrieval evaluation.
