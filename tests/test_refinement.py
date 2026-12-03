import math

import pytest
import torch
from torch_geometric.data import Data, Batch

from geomol.data import complete_edges
from geomol.refinement import mass_radial_features, MassRadialPrior, make_refinement
from geomol.training import epoch_learning_rate


def molecule(z, positions, y):
    return Data(z=torch.tensor(z), pos=torch.tensor(positions, dtype=torch.float64),
                edge_index=torch.empty(2, 0, dtype=torch.long),
                edge_attr=torch.empty(0, 4, dtype=torch.float64),
                complete_edge_index=complete_edges(len(z)), y=torch.tensor([[y]], dtype=torch.float64))


def example():
    return Batch.from_data_list([molecule([6, 1], [[0., 0., 0.], [1., 0., 0.]], 4.),
                                 molecule([8, 1], [[2., 1., 0.], [0., 0., 1.]], 6.)])


def test_mass_features_known_center():
    data = Batch.from_data_list([molecule([6, 1], [[0., 0., 0.], [1., 0., 0.]], 1.)])
    center = 1.008 / (12.011 + 1.008)
    expected = torch.tensor([[1., 1., 0., 0., 0., (1-center)**2, center**2, 0., 0., 0.]],
                            dtype=torch.float64)
    torch.testing.assert_close(mass_radial_features(data), expected)


def test_mass_features_symmetry_and_batch_isolation():
    data = example()
    q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    moved = data.clone()
    moved.pos = data.pos @ q + 2.
    torch.testing.assert_close(mass_radial_features(data), mass_radial_features(moved), atol=1e-10, rtol=1e-10)
    single = Batch.from_data_list([data.get_example(0)])
    torch.testing.assert_close(mass_radial_features(data)[0], mass_radial_features(single)[0])


def test_prior_fitted_only_on_train():
    train = example()
    prior = MassRadialPrior()
    with pytest.raises(RuntimeError, match="fitted"):
        prior(train)
    prior.fit([train], torch.device("cpu"))
    p = prior(train).clone()
    altered = train.clone()
    altered.y.fill_(1e9)
    torch.testing.assert_close(p, prior(altered))
    assert not list(prior.parameters())


@pytest.mark.parametrize("backbone,prior", [("distance", "centroid"), ("scalar", "centroid"),
    ("scalar-chemical", "centroid"), ("moments", "centroid"), ("moments", "mass")])
def test_refinement_variants(backbone, prior):
    data = example()
    model = make_refinement({"backbone": backbone, "prior": prior}, width=8, channels=2).double()
    model.calibrate([data], torch.device("cpu"))
    out = model(data)
    assert out.shape == data.y.shape and torch.isfinite(out).all()
    out.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_schedule():
    assert epoch_learning_rate(2e-4, 1, 75, "cosine") == pytest.approx(2e-4)
    assert epoch_learning_rate(2e-4, 75, 75, "cosine") == pytest.approx(1e-5)
    rates = [epoch_learning_rate(2e-4, i, 75, "cosine") for i in range(1, 76)]
    assert all(a > b for a, b in zip(rates, rates[1:]))
    assert epoch_learning_rate(2e-4, 25, 25, "fixed") == 2e-4
    with pytest.raises(ValueError):
        epoch_learning_rate(2e-4, 1, 75, "unknown")
