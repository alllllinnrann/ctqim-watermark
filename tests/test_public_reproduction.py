import numpy as np
import pytest

from ctqim.reproduce import auc, conservative_threshold, fit_identity, load_manifest, partial_auc


def test_identity_fit_and_tied_roc():
    source = np.arange(12, dtype=float).reshape(4, 3)
    observed = source * 1.5 + 2
    alpha, beta, std = fit_identity(source, observed)
    np.testing.assert_allclose(alpha, 1.5)
    np.testing.assert_allclose(beta, 2)
    assert (std > 0).all()
    assert auc(np.array([0, 1]), np.array([1, 2])) == pytest.approx(.875)
    assert partial_auc(np.array([0, 1]), np.array([1, 2])) >= 0


def test_conservative_ties_and_manifest():
    values = np.array([0., 1., 1., 1., 2.])
    threshold = conservative_threshold(values, .2)
    assert int((values >= threshold).sum()) <= 1
    rows = load_manifest(__import__('pathlib').Path('examples/prompts_demo.json'))
    assert {name: len(items) for name, items in rows.items()} == dict(offline=4, validation=8, test=8)
