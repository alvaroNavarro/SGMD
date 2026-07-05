# SemanticKITTI preparation

SGMD expects LiDAR scans, RGB images, calibration, poses, and semantic labels
under the same sequence directory.

```text
${SEMANTICKITTI_ROOT}/
`-- 08/
    |-- velodyne/
    |   |-- 000000.bin
    |   `-- ...
    |-- image_2/
    |   |-- 000000.png
    |   `-- ...
    |-- labels/
    |   |-- 000000.label
    |   `-- ...
    |-- calib.txt
    |-- poses.txt
    `-- times.txt
```

The number and ordering of LiDAR scans and RGB images must match. Labels are
required for training and quantitative segmentation evaluation, but not for
unlabelled inference.

SemanticKITTI data is not distributed with this repository. Download the KITTI
odometry scans, images, calibration files, and SemanticKITTI labels according
to the official licenses:

- https://www.semantic-kitti.org/dataset.html
- https://www.cvlibs.net/datasets/kitti/eval_odometry.php

Set the dataset location before running SGMD:

```bash
export SEMANTICKITTI_ROOT=/absolute/path/to/dataset/sequences
```
