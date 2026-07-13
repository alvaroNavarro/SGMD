# Internal Roadmap

This file tracks private maintenance and extension tasks that are not required
to interpret the current paper-v1 SemanticKITTI results.

## Article Extensions

1. Package landmark-aware re-ranking as a public protocol. The current release
   evaluates retrieved candidates but does not yet re-rank them inside the
   public script.
2. Add public reproducible adapters or documented imports for Scan Context,
   M2DP, MinkLoc3D, and Overlap Transformer under the same submap protocol.
3. Add cross-method comparison plotting once the baseline adapters are
   finalized.

## Engineering Follow-Up

1. Move the hard-coded SemanticKITTI train split `[00-07, 09, 10]` and
   validation split `[08]` into YAML.
2. Add a small GPU integration test covering one training step, phase
   transition, atomic resume, inference, descriptor extraction, and semantic
   consistency evaluation.
3. Add CI for compilation, `ruff`, Bash syntax, and CPU contract tests.
4. Either implement distributed/multi-GPU training or remove the currently
   exposed distributed placeholders; the supported training path is
   single-GPU CUDA.
5. Remove or isolate unsupported dataset code paths from the public
   SemanticKITTI-only release.
6. Remove or isolate legacy compatibility code after old checkpoints no
   longer need names such as `MMP_Net`, `MMPSS`, and the misspelled
   `constrastive_loss.py`.
7. Remove unused legacy utilities that introduce undeclared optional
   dependencies, such as the TensorFlow-based logger, or move them behind an
   extras group.
