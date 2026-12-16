"""Common calibrated models for the Phase 4 validation-only comparison."""
from geomol.acmn import CalibratedModel
from geomol.refinement import MassRadialPrior
from geomol.higher_order import HigherMomentNet
from geomol.egnn import EGNNBaseline
from geomol.painn import PaiNNBaseline


def make_comparison(spec):
    width, layers = spec["width"], spec["layers"]
    kind = spec["backbone"]
    if kind == "acmn":
        net = HigherMomentNet(width=width, layers=layers)
    elif kind == "egnn":
        net = EGNNBaseline(width=width, layers=layers)
    elif kind == "painn":
        net = PaiNNBaseline(width=width, layers=layers)
    else:
        raise ValueError("Unregistered backbone")
    if spec["prior"] not in ("mass", "none"):
        raise ValueError("Unregistered prior")
    model = CalibratedModel(net, residual=False)
    if spec["prior"] == "mass":
        model.radial = MassRadialPrior()
    return model
