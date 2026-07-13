import torch

from pc_processor.loss.constrastive_loss import FullContrastiveLoss


def test_spatial_memory_loss_is_finite_and_differentiable():
    loss_fn = FullContrastiveLoss(
        temperature=0.07,
        spatial_positive_distance=5.0,
        spatial_negative_exclusion_distance=10.0,
        spatial_hard_negative_topk=0,
        spatial_temporal_window=50,
    )
    z_i_raw = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0]],
        requires_grad=True,
    )
    z_i = torch.nn.functional.normalize(z_i_raw, dim=1)
    z_j = torch.nn.functional.normalize(
        torch.tensor([[0.9, 0.1], [0.1, 0.9]]),
        dim=1,
    )
    memory = torch.nn.functional.normalize(
        torch.tensor([[0.8, 0.2], [0.2, 0.8]]),
        dim=1,
    )
    query_metadata = {
        "seq": torch.tensor([0, 0]),
        "frame": torch.tensor([100, 200]),
        "pose": torch.tensor([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]]),
    }
    candidate_metadata = {
        "seq": torch.tensor([0, 0, 0, 0]),
        "frame": torch.tensor([100, 200, 0, 300]),
        "pose": torch.tensor([
            [0.0, 0.0, 0.0],
            [20.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [40.0, 0.0, 0.0],
        ]),
    }

    result = loss_fn(
        z_i,
        z_j,
        z_memory=memory,
        query_metadata=query_metadata,
        candidate_metadata=candidate_metadata,
    )
    assert torch.isfinite(result["L_total"])
    result["L_total"].backward()
    assert z_i_raw.grad is not None


if __name__ == "__main__":
    test_spatial_memory_loss_is_finite_and_differentiable()
    print("Spatial contrastive loss test passed")
