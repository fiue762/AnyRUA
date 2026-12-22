import numpy as np
import pytest
from freefall.sim import (
    CameraCalibration,
    project_world_to_pixel,
    unproject_pixel_to_world,
    sample_robust_depth,
    compute_displacement_and_clamp,
    JointSpec,
    KinematicChain,
    solve_dls_ik,
    interpolate_trajectory,
)
from freefall.sim import (
    make_franka_panda_chain,
    make_dual_arm_chain,
    parse_srl,
)
from sim_support.sandbox_renderer import (
    SimObject,
    SceneSpec,
    make_lookat_calibration,
    render_camera_view,
)


@pytest.mark.parametrize("convention", ["opencv", "opengl", "sapien"])
def test_roundtrip(convention):
    c = CameraCalibration(
        "head", 320, 240, np.array([[200.0, 0, 160], [0, 200, 120], [0, 0, 1]]), np.eye(4), convention
    )
    p, _ = unproject_pixel_to_world(123, 87, 1.2, c)
    assert np.allclose(project_world_to_pixel(p, c), [123, 87, 1.2], atol=1e-10)
    recovered, _ = unproject_pixel_to_world(123, 87, None, c, fallback_ref_point=p)
    assert np.linalg.norm(recovered - p) < 1e-6


def test_depth_and_clamp():
    depth = np.ones((7, 7))
    depth[:2] = np.nan
    depth[2] = 100
    assert sample_robust_depth(depth, 3, 3) == 1
    for cm in (2, 6, 14):
        _, delta = compute_displacement_and_clamp(np.zeros(3), np.ones(3), cm)
        assert np.linalg.norm(delta) == pytest.approx(cm / 100)


def test_jacobian_and_ik():
    chain = KinematicChain(
        np.zeros(3),
        np.eye(3),
        [
            JointSpec(str(i), axis, (0, 0, 0.12), -3, 3, 0.2)
            for i, axis in enumerate([(0, 0, 1), (0, 1, 0), (1, 0, 0)] * 2)
        ],
        np.array([0, 0, 0.1]),
    )
    q = np.full(6, 0.2)
    jac = chain.geometric_jacobian(q)
    epsilon = 1e-6
    fd = np.column_stack(
        [
            (
                chain.forward_kinematics(q + epsilon * np.eye(6)[i])[0]
                - chain.forward_kinematics(q - epsilon * np.eye(6)[i])[0]
            )
            / (2 * epsilon)
            for i in range(6)
        ]
    )
    assert np.linalg.norm(jac[:3] - fd) < 1e-4
    target = chain.forward_kinematics(q + 0.1)[0]
    result = solve_dls_ik(chain, q, target)
    assert result.residual_m < 0.002
    trajectory = interpolate_trajectory(q, q + 0.1)
    assert np.allclose(trajectory[0], q)
    assert np.allclose(trajectory[-1], q + 0.1)
    assert np.all(np.diff(trajectory, axis=0) >= 0)


@pytest.mark.parametrize(
    "chain", [make_franka_panda_chain(), make_dual_arm_chain("left"), make_dual_arm_chain("right")]
)
def test_factory_chains(chain):
    q = np.array([j.rest for j in chain.joints])
    epsilon = 1e-6
    fd = np.column_stack(
        [
            (
                chain.forward_kinematics(q + epsilon * np.eye(7)[i])[0]
                - chain.forward_kinematics(q - epsilon * np.eye(7)[i])[0]
            )
            / (2 * epsilon)
            for i in range(7)
        ]
    )
    assert np.allclose(chain.geometric_jacobian(q)[:3], fd, atol=1e-6)
    targets = [[0.22, 0.1, 1.0], [0.15, -0.15, 1.2], [0.22, 0, 0.9]]
    for target in targets:
        result = solve_dls_ik(chain, q, np.array(target))
        assert result.residual_m < 0.002


def test_srl_forms():
    assert parse_srl("r fwd 12 up 4")[0].dx_cm == 12
    assert parse_srl("l back 15 left 3")[0].dy_cm == 3
    for macro in (
        "grasp",
        "grasp_lift",
        "release",
        "open",
        "close",
        "ready",
        "retract",
        "home",
        "reset",
    ):
        assert parse_srl("r " + macro)[0].name == macro
    assert len(parse_srl("click head 320 180; click right_wrist 128 128; arm dual; scale med; steer on")) == 5
    for invalid in ("r fwd", "r fwd nan", "scale huge", "click head a 2", "r nonsense"):
        with pytest.raises(ValueError):
            parse_srl(invalid)


def test_renderer_metric_depth():
    bottle = SimObject("one", "juice", "juice", (0.5, 0, 1.1), (0.05, 0.05, 0.18), (240, 220, 50))
    scene = SceneSpec((30, 30, 40), [{"pos": (0.5, 0, 0.98), "size": (0.5, 0.8, 0.02)}], [bottle])
    calibration = make_lookat_calibration("head", 320, 240, (0, 0, 1.15), bottle.pos)
    frame = render_camera_view(calibration, scene, {})
    u, v, _ = project_world_to_pixel(bottle.pos, calibration)
    assert frame.segmentation[round(v), round(u)] == 1
    point, _ = unproject_pixel_to_world(u, v, sample_robust_depth(frame.depth, u, v), calibration)
    assert np.linalg.norm(point - bottle.pos) < 0.04
