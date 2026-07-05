import torch

from tasks.SGMD_eval.descriptor_evaluation import (
    DescriptorEvaluator,
    build_temporal_submaps,
    load_descriptor_artifact,
)


def test_descriptor_artifact_and_recall(tmp_path):
    descriptors = torch.tensor(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.99, 0.01],
            [0.01, 0.99],
        ]
    )
    poses = torch.eye(4).repeat(4, 1, 1)
    poses[:, 0, 3] = torch.tensor([0.0, 20.0, 0.5, 20.5])
    artifact_path = tmp_path / "descriptors.pt"
    torch.save(
        {
            "schema_version": 1,
            "descriptors": descriptors,
            "frame_ids": torch.tensor([0, 1, 100, 101]),
            "poses": poses,
        },
        artifact_path,
    )

    _, loaded, frame_ids, loaded_poses = load_descriptor_artifact(
        artifact_path
    )
    evaluator = DescriptorEvaluator(
        descriptors=loaded,
        frame_ids=frame_ids,
        poses=loaded_poses,
        k_values=[1, 2],
        distance_thresholds=[1.0],
        temporal_exclusion=10,
    )
    metrics, _, candidates = evaluator.evaluate()

    assert metrics["recall_at_k"]["1.0m"]["1"] == 1.0
    assert metrics["mrr"]["1.0m"] == 1.0
    assert candidates


def test_temporal_submap_contract():
    descriptors = torch.eye(4)
    frame_ids = torch.arange(4)
    poses = torch.eye(4).repeat(4, 1, 1)
    poses[:, 0, 3] = torch.arange(4).float()

    pooled, pooled_ids, pooled_poses = build_temporal_submaps(
        descriptors,
        frame_ids,
        poses,
        window_size=2,
        stride=2,
    )

    assert pooled.shape == (2, 4)
    assert pooled_ids.tolist() == [0, 2]
    assert pooled_poses[:, 0, 3].tolist() == [0.5, 2.5]
    assert torch.allclose(torch.linalg.norm(pooled, dim=1), torch.ones(2))
