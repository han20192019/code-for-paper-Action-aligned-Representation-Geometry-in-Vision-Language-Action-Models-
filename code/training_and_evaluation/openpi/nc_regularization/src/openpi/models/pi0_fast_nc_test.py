# ruff: noqa: SLF001

import jax.numpy as jnp
import numpy as np

from openpi.models import pi0_fast


def _nc_terms(features, token_ids, token_mask, *, min_tokens=1, gnc2_weight=1.0):
    return pi0_fast._compute_nc_terms(
        jnp.asarray(features, dtype=jnp.float32),
        jnp.asarray(token_ids, dtype=jnp.int32),
        jnp.asarray(token_mask, dtype=jnp.bool_),
        num_action_token_classes=8,
        min_tokens=min_tokens,
        gnc2_weight=gnc2_weight,
        eps=1e-6,
    )


def test_nc_terms_vanish_for_collapsed_balanced_two_class_features():
    features = [[[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]]]
    token_ids = [[0, 0, 1, 1]]
    token_mask = [[True, True, True, True]]

    nc1, gnc2, nc_loss, num_valid, num_classes = _nc_terms(features, token_ids, token_mask)

    np.testing.assert_allclose(nc1, 0.0, atol=1e-6)
    np.testing.assert_allclose(gnc2, 0.0, atol=1e-6)
    np.testing.assert_allclose(nc_loss, 0.0, atol=1e-6)
    np.testing.assert_allclose(num_valid, 4.0)
    np.testing.assert_allclose(num_classes, 2.0)


def test_nc_terms_require_minimum_token_support():
    features = [[[1.0, 0.0], [1.2, 0.0], [-1.0, 0.0], [-0.8, 0.0]]]
    token_ids = [[0, 0, 1, 1]]
    token_mask = [[True, True, True, True]]

    nc1, gnc2, nc_loss, num_valid, num_classes = _nc_terms(
        features,
        token_ids,
        token_mask,
        min_tokens=5,
    )

    np.testing.assert_allclose((nc1, gnc2, nc_loss), 0.0, atol=1e-6)
    np.testing.assert_allclose(num_valid, 4.0)
    np.testing.assert_allclose(num_classes, 2.0)


def test_nc_loss_combines_finite_nc1_and_weighted_gnc2():
    features = [
        [
            [1.0, 0.0],
            [1.2, 0.1],
            [0.0, 1.0],
            [0.1, 0.7],
            [-1.0, 0.0],
            [-0.7, 0.3],
        ]
    ]
    token_ids = [[0, 0, 1, 1, 2, 2]]
    token_mask = [[True, True, True, True, True, True]]

    nc1, gnc2, nc_loss, num_valid, num_classes = _nc_terms(
        features,
        token_ids,
        token_mask,
        gnc2_weight=2.5,
    )

    assert np.isfinite(np.asarray([nc1, gnc2, nc_loss])).all()
    assert float(nc1) > 0.0
    assert float(gnc2) >= 0.0
    np.testing.assert_allclose(nc_loss, nc1 + 2.5 * gnc2, rtol=1e-5)
    np.testing.assert_allclose(num_valid, 6.0)
    np.testing.assert_allclose(num_classes, 3.0)
