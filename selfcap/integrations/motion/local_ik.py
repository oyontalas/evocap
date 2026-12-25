"""Local (in-process) inverse kinematics, replacing cap-x's remote PyRoKi server.

cap-x's ``FrankaControlPrivilegedApi`` (see
``selfcap.integrations.franka.control_privileged``) solves IK by POSTing to a
PyRoKi HTTP server (``selfcap.integrations.motion.pyroki.init_pyroki``), which
itself wraps a JAX-based nonlinear least-squares solver
(``selfcap.integrations.motion.pyroki_context``) running as a *separate
process* launched from YAML ``api_servers``.

For this project's lean, dependency-light basic experiment we don't want to
require standing up that server (and its ``jax``/``jaxls``/``robot_descriptions``
dependency chain) just to solve IK for a 7-DOF arm whose MuJoCo model we
already have loaded in-process. This module implements a drop-in replacement
with the *same call signature* the control APIs expect:

    ik_solve_fn(target_pose_wxyz_xyz: np.ndarray, prev_cfg: np.ndarray | None) -> np.ndarray

using a damped-least-squares (Levenberg-Marquardt style) Jacobian IK solver
that reads/writes the MuJoCo simulation state already held by the
``RobosuiteBaseEnv`` the API is attached to. The heavy lifting (numeric
Jacobians, forward kinematics) is delegated to MuJoCo/robosuite's own
bindings, so no additional simulator or robot model needs to be loaded.

This is a deliberate substitution, not a hidden approximation: it is called
out in the project README, and the original remote-PyRoKi path
(``selfcap.integrations.motion.pyroki``) is kept unmodified for anyone running
with the full cap-x server stack (e.g. on a GPU machine with network access).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

# Panda arm joints as named by robosuite for a robot instantiated as robot0.
_DEFAULT_ARM_JOINTS = [f"robot0_joint{i}" for i in range(1, 8)]


def _wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    return np.array([q[1], q[2], q[3], q[0]], dtype=np.float64)


def _rotvec_error(current_xyzw: np.ndarray, target_xyzw: np.ndarray) -> np.ndarray:
    """Rotation-vector error that rotates ``current`` onto ``target``."""
    from scipy.spatial.transform import Rotation as SciRotation

    r_cur = SciRotation.from_quat(current_xyzw)
    r_tgt = SciRotation.from_quat(target_xyzw)
    r_err = r_tgt * r_cur.inv()
    return r_err.as_rotvec()


def init_local_pyroki(
    env,
    *,
    ee_body_name: str = "gripper0_right_eef",
    arm_joint_names: list[str] | None = None,
    max_iters: int = 150,
    step_clip: float = 0.35,
    damping: float = 0.05,
    tol: float = 1e-4,
) -> Callable[..., np.ndarray]:
    """Build a PyRoKi-compatible ``ik_solve_fn`` for ``env``'s MuJoCo model.

    Args:
        env: A ``RobosuiteBaseEnv`` (or subclass) whose ``robosuite_env.sim``
            provides the MuJoCo model to solve IK against.
        ee_body_name: MuJoCo body name for the end-effector (gripper) frame.
        arm_joint_names: Names of the (7) arm joints to solve for. Defaults
            to the standard robosuite Panda ``robot0_jointN`` names.
        max_iters: Maximum damped-least-squares iterations.
        step_clip: Maximum per-iteration joint step (radians), for stability.
        damping: Levenberg-Marquardt damping factor.
        tol: Position+rotation error norm at which to stop early.

    Returns:
        ``ik_solve_fn(target_pose_wxyz_xyz, prev_cfg=None) -> (8,) np.ndarray``
        an 8-vector whose first 7 entries are the solved arm joint angles and
        whose last entry mirrors ``prev_cfg``'s gripper slot (unused by
        callers, kept only for shape-compatibility with PyRoKi's combined
        arm+gripper config vector).
    """
    joint_names = arm_joint_names or _DEFAULT_ARM_JOINTS

    def ik_solve_fn(target_pose_wxyz_xyz: np.ndarray, prev_cfg: np.ndarray | None = None) -> np.ndarray:
        sim = env.robosuite_env.sim
        target_pose_wxyz_xyz = np.asarray(target_pose_wxyz_xyz, dtype=np.float64).reshape(8) \
            if len(target_pose_wxyz_xyz) == 8 else np.asarray(target_pose_wxyz_xyz, dtype=np.float64)
        target_quat_wxyz = target_pose_wxyz_xyz[:4]
        target_pos_base = target_pose_wxyz_xyz[4:7] if len(target_pose_wxyz_xyz) >= 7 else target_pose_wxyz_xyz[4:]

        # Targets from the control APIs are expressed in the robot base frame
        # (matching PyRoKi's URDF-relative convention); transform to world
        # frame since MuJoCo forward kinematics reports world-frame poses.
        import viser.transforms as vtf

        base_tf = vtf.SE3(wxyz_xyz=env.base_link_wxyz_xyz)
        target_world = base_tf @ vtf.SE3.from_rotation_and_translation(
            rotation=vtf.SO3(wxyz=target_quat_wxyz),
            translation=target_pos_base,
        )
        target_pos = target_world.translation()
        target_quat_xyzw = _wxyz_to_xyzw(target_world.rotation().wxyz)

        qpos_adr = [sim.model.get_joint_qpos_addr(n) for n in joint_names]
        qvel_adr = [sim.model.get_joint_qvel_addr(n) for n in joint_names]

        # Snapshot state so this "virtual" solve has no side effects on env.
        qpos_snapshot = sim.data.qpos.copy()

        if prev_cfg is not None and len(prev_cfg) >= 7:
            q = np.asarray(prev_cfg[:7], dtype=np.float64).copy()
        else:
            q = np.array([sim.data.qpos[a] for a in qpos_adr], dtype=np.float64)

        body_id = sim.model.body_name2id(ee_body_name)
        n_dof = sim.model.nv

        try:
            for _ in range(max_iters):
                for a, val in zip(qpos_adr, q, strict=False):
                    sim.data.qpos[a] = val
                sim.forward()

                cur_pos = np.asarray(sim.data.xpos[body_id], dtype=np.float64)
                cur_quat_wxyz = np.asarray(sim.data.xquat[body_id], dtype=np.float64)
                cur_quat_xyzw = _wxyz_to_xyzw(cur_quat_wxyz)

                pos_err = target_pos - cur_pos
                rot_err = _rotvec_error(cur_quat_xyzw, target_quat_xyzw)
                err = np.concatenate([pos_err, rot_err])

                if np.linalg.norm(err) < tol:
                    break

                # robosuite's binding exposes get_body_jacp/get_body_jacr returning
                # a flat (3*nv,) or (3, nv) array depending on version; normalize.
                jp = np.asarray(sim.data.get_body_jacp(ee_body_name)).reshape(3, n_dof)
                jr = np.asarray(sim.data.get_body_jacr(ee_body_name)).reshape(3, n_dof)

                jac = np.vstack([jp[:, qvel_adr], jr[:, qvel_adr]])  # (6, 7)

                jjt = jac @ jac.T + (damping**2) * np.eye(6)
                dq = jac.T @ np.linalg.solve(jjt, err)
                dq = np.clip(dq, -step_clip, step_clip)
                q = q + dq
        finally:
            sim.data.qpos[:] = qpos_snapshot
            sim.forward()

        gripper_slot = float(prev_cfg[-1]) if prev_cfg is not None and len(prev_cfg) >= 8 else 0.0
        return np.concatenate([q, [gripper_slot]]).astype(np.float64)

    return ik_solve_fn


__all__ = ["init_local_pyroki"]
