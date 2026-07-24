import numpy as np

from physics_audit.checks.tensors import representation_consistency, tensor_symmetry, tensor_trace
from physics_audit.models import Field, Grid, Trajectory


def test_3d_five_component_tensor_is_trace_free_and_symmetric(tmp_path):
    values = np.zeros((2, 2, 2, 5))
    values[..., 0] = 1.0
    values[..., 1] = -0.25
    values[..., 2] = 0.1
    values[..., 3] = 0.2
    values[..., 4] = -0.3
    traj = Trajectory(
        time=np.array([0.0]),
        grid=Grid(("x", "y", "z"), (2, 2, 2), (1.0, 1.0, 1.0), (True, True, True)),
        fields={"R": Field("R", values, ("x", "y", "z", "a"))},
        metadata={},
        source=tmp_path / "synthetic.nc",
    )

    trace = tensor_trace(traj, "R", warn_tolerance=1.0e-12, fail_tolerance=1.0e-9)
    symmetry = tensor_symmetry(traj, "R", warn_tolerance=1.0e-12, fail_tolerance=1.0e-9)

    assert trace.status == "pass"
    assert symmetry.status == "pass"


def test_3d_q_representation_consistency_reconstructs_trace_free_tensor(tmp_path):
    values = np.zeros((2, 2, 2, 5))
    values[..., 0] = 0.5
    values[..., 1] = -0.125
    values[..., 2] = 0.2
    values[..., 3] = -0.1
    values[..., 4] = 0.05
    traj = Trajectory(
        time=np.array([0.0]),
        grid=Grid(("x", "y", "z"), (2, 2, 2), (1.0, 1.0, 1.0), (True, True, True)),
        fields={"q": Field("q", values, ("x", "y", "z", "a"))},
        metadata={},
        source=tmp_path / "synthetic.nc",
    )

    check = representation_consistency(traj, "q", warn_tolerance=1.0e-12, fail_tolerance=1.0e-9)

    assert check.status == "pass"
