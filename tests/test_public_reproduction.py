import numpy as np
import pytest

from ctqim.reproduce import auc, conservative_threshold, fit_identity, load_manifest, partial_auc
from ctqim.experiments.deployment_ranking import fixed_reader_risk, rank_deployment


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


def test_fixed_reader_retains_bias_signed_gain_and_population_mse():
    source = np.arange(12, dtype=float).reshape(4, 3)
    alpha = np.array([-2., 1., 3.])
    beta = np.array([5., -2., 1.])
    error = np.array([[1., 0., -1.], [1., 2., 1.],
                      [1., 0., -1.], [1., 2., 1.]])
    observed = (source + error) * alpha + beta
    risk = fixed_reader_risk(source, {'attack': observed}, alpha, beta, ['attack'])
    np.testing.assert_allclose(risk['condition_mse'], [[1., 2., 1.]])
    np.testing.assert_allclose(risk['condition_bias'], [[1., 1., 0.]])
    np.testing.assert_allclose(risk['condition_mse'][0],
                               error.var(axis=0, ddof=0) + error.mean(axis=0)**2)


def test_ranking_uses_allowed_conditions_and_rgb_cost_only():
    source = np.arange(12, dtype=float).reshape(4, 3)
    observed = {'identity': source, 'attack': source + [3., 1., 2.],
                'excluded': np.full_like(source, np.nan)}
    indices, costs, risk = rank_deployment(
        source, observed, np.ones(3), np.zeros(3), [1., 10., .5],
        ['identity', 'attack'], count=3, return_diagnostics=True)
    np.testing.assert_allclose(costs, [9., 10., 2.])
    np.testing.assert_array_equal(indices, [2, 0, 1])
    np.testing.assert_allclose(risk['worst_mse'], [9., 1., 4.])
    # Selecting Identity alone must not even depend on the excluded attack.
    indices, costs = rank_deployment(source, observed, np.ones(3), np.zeros(3),
                                    np.ones(3), ['identity'], count=3)
    np.testing.assert_array_equal(indices, [0, 1, 2])
    np.testing.assert_allclose(costs, 0.)
    with pytest.raises(ValueError, match='allowed'):
        rank_deployment(source, observed, np.ones(3), np.zeros(3), np.ones(3), [], 1)


def test_make_key_saves_mse_and_qim_roundtrip(tmp_path, monkeypatch):
    import torch
    import ctqim.reproduce as reproduction
    from ctqim.injection import qim_transport

    rng = np.random.default_rng(47)
    source = rng.normal(size=(8, 256))
    alpha = np.linspace(-2., -1., 256)
    beta = np.linspace(.1, .3, 256)
    observation = np.stack([source * alpha + beta + j * .001
                            for j in range(len(reproduction.ATTACKS))], axis=1)
    monkeypatch.setattr(reproduction, 'probe_cost', lambda *args: np.ones(256))
    key = reproduction.make_key(None, tmp_path, source, observation, [], 144, 1.6, 256)
    with np.load(tmp_path / 'ranking_diagnostics.npz', allow_pickle=False) as diag:
        assert diag['condition_mse'].shape == (13, 256)
        np.testing.assert_allclose(diag['cost'], diag['rgb_cost'] * diag['worst_mse'])
        np.testing.assert_allclose(diag['condition_mse'][-1], (.012/alpha)**2,
                                   rtol=1e-10, atol=1e-15)
    # Source-coordinate QIM -> signed affine observation -> production reader.
    carrier = torch.eye(256)[:, key['indices']]
    written = qim_transport(torch.tensor(source[:1], dtype=torch.float32), carrier,
                            key['pilot'], steps=key['steps'], dither=key['dither'])
    projected = written.numpy()[0] * alpha + beta
    assert reproduction.score_projection(projected, key) == pytest.approx(.5, abs=2e-6)
