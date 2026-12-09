import numpy as np
import torch

from nc_dp.action_groups import fit_kmeans, standardize_libero_actions


def test_kmeans_is_deterministic() -> None:
    actions = torch.tensor([[0.0], [0.1], [4.9], [5.0]])
    first = fit_kmeans(actions, num_clusters=2, num_iters=10, seed=0)
    second = fit_kmeans(actions, num_clusters=2, num_iters=10, seed=0)
    assert torch.equal(first[0], second[0])
    assert torch.equal(first[1], second[1])


def test_libero_gripper_conversion() -> None:
    actions = np.array([[2.0, -0.5], [3.0, 0.25], [4.0, 2.0]], dtype=np.float32)
    converted = standardize_libero_actions(actions)
    np.testing.assert_allclose(converted[:, -1], [1.0, 0.75, 0.0])
    np.testing.assert_allclose(converted[:, 0], actions[:, 0])
