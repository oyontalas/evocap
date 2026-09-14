from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as SciRotation

from envs.base import (
    BaseEnv,
)
from integrations.base_api import ApiBase
from integrations.franka.common import (
    apply_tcp_offset,
    close_gripper as _close_gripper,
    open_gripper as _open_gripper,
)
import os

from integrations.motion.local_ik import init_local_pyroki
from integrations.motion.pyroki import init_pyroki


# ------------------------------- Control API ------------------------------
class FrankaControlPrivilegedApi(ApiBase):
    """Robot control helpers for Franka.

    Functions:
      - get_object_pose(object_name: str) -> (position: np.ndarray, quaternion_wxyz: np.ndarray):
      - sample_grasp_pose(object_name: str) -> (position: np.ndarray, quaternion_wxyz: np.ndarray):
      - goto_pose(position: np.ndarray, quaternion_wxyz: np.ndarray, z_approach: float = 0.0) -> None
      - open_gripper() -> None
      - close_gripper() -> None
    """

    # Offset from the local-IK end-effector body (gripper0_right_eef) to the
    # fingertip midpoint, along the gripper's own local +z. cap-x's original
    # value here (-0.107) was calibrated for its remote PyRoKi solver's own
    # end-effector link convention; ``integrations.motion.local_ik``
    # solves IK directly for the ``gripper0_right_eef`` body instead, which
    # (per this MuJoCo model) sits only ~1.14cm from the fingertip midpoint,
    # not ~10.7cm -- reusing cap-x's constant unmodified made every grasp
    # close ~9.6cm above the target object. Measured via the two
    # ``gripper0_right_finger_jointN_tip`` body positions at a neutral pose;
    # see ``evocap/docs/`` for the calibration script.
    _TCP_OFFSET = np.array([0.0, 0.0, -0.0114], dtype=np.float64)

    def __init__(self, env: BaseEnv, multi_turn: bool = False) -> None:
        super().__init__(env)
        # cap-x solves IK by calling a remote PyRoKi HTTP server (JAX-based).
        # By default this project instead solves IK in-process against the
        # env's own MuJoCo model (see integrations.motion.local_ik),
        # so the privileged control API works with no extra server process
        # and no jax/pyroki dependency. Set EVOCAP_USE_REMOTE_PYROKI=1 to
        # use the original cap-x remote-server IK path instead (requires
        # launching evocap.serving.launch_pyroki_server separately).
        if os.environ.get("EVOCAP_USE_REMOTE_PYROKI") == "1":
            self.ik_solve_fn = init_pyroki()
        else:
            self.ik_solve_fn = init_local_pyroki(env)
        self.cfg = None
        self.multi_turn = multi_turn

    def functions(self) -> dict[str, Any]:
        base_functions = {
            "get_object_pose": self.get_object_pose,
            "sample_grasp_pose": self.sample_grasp_pose,
            "goto_pose": self.goto_pose,
            "open_gripper": self.open_gripper,
            "close_gripper": self.close_gripper,
            # "home_pose": self.home_pose,
        }
        # if self.multi_turn:
        #     base_functions["breakpoint_code_block"] = self.breakpoint_code_block
        return base_functions

    def get_object_pose(
        self, object_name: str, return_bbox_extent: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Get the pose of an object in the environment from a natural language description.
        The quaternion from get_object_pose may be unreliable, so disregard it and use the grasp pose quaternion OR (0, 0, 1, 0) wxyz as the gripper down orientation if using this for placement position.

        Args:
            object_name: The name of the object to get the pose of.

        Returns:
            position: (3,) XYZ in meters.
            quaternion_wxyz: (4,) WXYZ unit quaternion.
            bbox_extent: (3,) object extent in meters of x, y, z axes respectively in the world frame (full side length, not half-length extent). If return_bbox_extent is False, returns None.
        """
        obs = self._env.get_observation()
        slot = self._resolve_slot(object_name)
        pose = obs["cube_poses"][slot]
        extent = np.asarray(obs["cube_poses"].get(f"{slot}_extent", [0.05, 0.05, 0.05]))
        return pose[:3], pose[3:], extent

    # Color -> cube_poses slot mapping. Envs with fewer cubes simply don't
    # populate the unused slots in ``obs["cube_poses"]``; envs with more
    # cubes (e.g. the 3-cube tower task) add "tertiary" here rather than
    # inventing a second, incompatible API -- every task shares one atomic
    # tool surface (2.1: "代码是 llm 和感知工具的有效接口").
    _COLOR_TO_SLOT: dict[str, str] = {
        "red": "primary",
        "green": "secondary",
        "blue": "tertiary",
    }

    def _resolve_slot(self, object_name: str) -> str:
        name = object_name.lower()
        if "cube" not in name:
            raise ValueError(f"Invalid object name: {object_name}")
        for color, slot in self._COLOR_TO_SLOT.items():
            if color in name:
                return slot
        raise ValueError(f"Invalid object name: {object_name}")

    def sample_grasp_pose(self, object_name: str) -> tuple[np.ndarray, np.ndarray]:
        """Sample a grasp pose for an object in the environment from a natural language description.
        Do use the grasp sample quaternion from sample_grasp_pose.

        Args:
            object_name: The name of the object to sample a grasp pose for.

        Returns:
            position: (3,) XYZ in meters.
            quaternion_wxyz: (4,) WXYZ unit quaternion.
        """
        obs = self._env.get_observation()
        slot = self._resolve_slot(object_name)
        return obs["cube_poses"][slot][:3], np.array([0, 0, 1, 0])

    def goto_pose(
        self, position: np.ndarray, quaternion_wxyz: np.ndarray, z_approach: float = 0.0
    ) -> None:
        """Go to pose using Inverse Kinematics.
        There is no need to call a second goto_pose with the same position and quaternion_wxyz after calling it with z_approach.
        Args:
            position: (3,) XYZ in meters.
            quaternion_wxyz: (4,) WXYZ unit quaternion.
            z_approach: (float) Z-axis distance offset for goto_pose insertion approach motion. Will first arrive at position + z_approach meters in Z-axis before moving to the requested pose. Useful for more precise grasp approaches. Default is 0.0.
        Returns:
            None
        """

        pos = np.asarray(position, dtype=np.float64).reshape(3)
        quat_wxyz = np.asarray(quaternion_wxyz, dtype=np.float64).reshape(4)
        offset_pos = apply_tcp_offset(pos, quat_wxyz, self._TCP_OFFSET)
        rot = SciRotation.from_quat(
            np.array([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]], dtype=np.float64)
        )

        if z_approach != 0.0:
            z_offset_pos = offset_pos + rot.apply(np.array([0, 0, -z_approach]))
            self._solve_and_move(quat_wxyz, z_offset_pos)

        self._solve_and_move(quat_wxyz, offset_pos)

    def _solve_and_move(self, quat_wxyz: np.ndarray, target_pos: np.ndarray) -> None:
        """Solve IK and move to target position (helper to reduce goto_pose duplication)."""
        if self.cfg is None:
            self.cfg = self.ik_solve_fn(
                target_pose_wxyz_xyz=np.concatenate([quat_wxyz, target_pos]),
            )
        else:
            self.cfg = self.ik_solve_fn(
                target_pose_wxyz_xyz=np.concatenate([quat_wxyz, target_pos]),
                prev_cfg=self.cfg,
            )
        joints = np.asarray(self.cfg[:-1], dtype=np.float64).reshape(7)
        # cap-x's original remote-PyRoKi solver warm-starts from a nonlinear
        # least-squares solve that tends to stay near the previous joint
        # branch. Our local Jacobian DLS solver (see
        # ``integrations.motion.local_ik``) occasionally converges
        # to a different periodic branch of a revolute joint for large
        # pose changes (e.g. pick -> place), requiring a much bigger single
        # joint swing than ``move_to_joints_blocking``'s default 100-step
        # budget reliably tracks -- causing a "solved but never actually
        # reached" grasp/placement pose. 250 steps (12.5s of sim time)
        # comfortably covers this without materially slowing trials down.
        self._env.move_to_joints_blocking(joints, max_steps=250)

    def open_gripper(self) -> None:
        """Open gripper fully.

        Args:
            None
        """
        _open_gripper(self._env, steps=40)

    def close_gripper(self) -> None:
        """Close gripper fully.

        Args:
            None
        """
        _close_gripper(self._env, steps=60)

    def home_pose(self) -> None:
        """
        Move the robot to a safe home pose.
        Args:
            None
        Returns:
            None
        """

        # joints = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.8])
        joints = np.array(
            [
                -2.95353726e-02,
                1.69197371e-01,
                2.39244731e-03,
                -2.64089311e00,
                -2.01237851e-03,
                2.94565778e00,
                8.31390616e-01,
            ]
        )
        self._env.move_to_joints_blocking(joints)
