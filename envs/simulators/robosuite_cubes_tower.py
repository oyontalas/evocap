"""3-cube ORDERED tower task -- the harder validation benchmark for EvoCAP's
self-improvement loop (vs. the 2-cube cube_lift/cube_stack/cube_restack
tasks copied from cap-x/selfcap).

Unlike ``robosuite_cubes.py``/``robosuite_cubes_restack.py`` (which reuse
robosuite's built-in ``Stack`` env, hardcoded to exactly 2 cubes: cubeA/
cubeB), this task needs a genuinely 3-object environment plus an ordering-
aware success check, so it subclasses ``ManipulationEnv`` directly following
the same structure as ``robosuite.environments.manipulation.stack.Stack``.

Why this is harder (motivating the self-improvement claim): a single-shot
"stack A on B" routine composes twice, back-to-back, with the *second* call
needing to reuse the (moved) result of the *first* -- so a policy that only
ever hardcodes literal object names for one pairing generalizes poorly, but
a policy that has abstracted out a parameterized ``stack_on(top, base)``
skill (exactly what ``evocap.evolver`` is designed to distill, see
``evocap.llm.mock``'s ``_CANNED_SKILL_PROPOSALS["cube_stack"]``) can solve it
by calling that skill twice. Order matters for success (blue bottom -> red
middle -> green top), so a lucky one-shot random arrangement essentially
never satisfies it by chance, unlike a 2-cube stack.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import robosuite as suite
import viser.transforms as vtf
from robosuite.controllers.composite.composite_controller_factory import (
    load_composite_controller_config,
)
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import CustomMaterial
from robosuite.utils.observables import Observable, sensor
from robosuite.utils.placement_samplers import UniformRandomSampler
from robosuite.utils.transform_utils import convert_quat

from envs.simulators.robosuite_base import RobosuiteBaseEnv

# Bottom -> top target order. Matches FrankaControlPrivilegedApi's
# color -> slot mapping (red=primary, green=secondary, blue=tertiary).
_TOWER_ORDER = ("cubeC", "cubeA", "cubeB")  # blue, red, green


class ThreeCubeTower(ManipulationEnv):
    """Stack 3 cubes in a specific bottom-to-top color order: blue, red, green.

    Structurally mirrors ``robosuite.environments.manipulation.stack.Stack``
    (same reward/contact-check idioms), generalized from 2 to 3 objects and
    from "any pairing counts" to "only this exact order counts".
    """

    def __init__(
        self,
        robots,
        env_configuration="default",
        controller_configs=None,
        gripper_types="default",
        base_types="default",
        initialization_noise="default",
        table_full_size=(0.8, 0.8, 0.05),
        table_friction=(1.0, 5e-3, 1e-4),
        use_camera_obs=True,
        use_object_obs=True,
        reward_scale=1.0,
        reward_shaping=False,
        placement_initializer=None,
        has_renderer=False,
        has_offscreen_renderer=True,
        render_camera="frontview",
        render_collision_mesh=False,
        render_visual_mesh=True,
        render_gpu_device_id=-1,
        control_freq=20,
        lite_physics=True,
        horizon=1000,
        ignore_done=False,
        hard_reset=True,
        camera_names="agentview",
        camera_heights=256,
        camera_widths=256,
        camera_depths=False,
        camera_segmentations=None,
        renderer="mjviewer",
        renderer_config=None,
        seed=None,
        cube_length=0.02,
    ):
        self.cube_length = cube_length
        self.table_full_size = table_full_size
        self.table_friction = table_friction
        self.table_offset = np.array((0, 0, 0.8))
        self.reward_scale = reward_scale
        self.reward_shaping = reward_shaping
        self.use_object_obs = use_object_obs
        self.placement_initializer = placement_initializer

        super().__init__(
            robots=robots,
            env_configuration=env_configuration,
            controller_configs=controller_configs,
            base_types=base_types,
            gripper_types=gripper_types,
            initialization_noise=initialization_noise,
            use_camera_obs=use_camera_obs,
            has_renderer=has_renderer,
            has_offscreen_renderer=has_offscreen_renderer,
            render_camera=render_camera,
            render_collision_mesh=render_collision_mesh,
            render_visual_mesh=render_visual_mesh,
            render_gpu_device_id=render_gpu_device_id,
            control_freq=control_freq,
            lite_physics=lite_physics,
            horizon=horizon,
            ignore_done=ignore_done,
            hard_reset=hard_reset,
            camera_names=camera_names,
            camera_heights=camera_heights,
            camera_widths=camera_widths,
            camera_depths=camera_depths,
            camera_segmentations=camera_segmentations,
            renderer=renderer,
            renderer_config=renderer_config,
            seed=seed,
        )

    # ------------------------------------------------------------------
    def _pair_stacked(self, top_body_id: int, top_geoms, base_geoms) -> bool:
        top_pos = self.sim.data.body_xpos[top_body_id]
        top_lifted = top_pos[2] > self.table_offset[2] + 0.02
        touching = self.check_contact(top_geoms, base_geoms)
        grasping_top = self._check_grasp(gripper=self.robots[0].gripper, object_geoms=top_geoms)
        return bool(top_lifted and touching and not grasping_top)

    def staged_rewards(self):
        """Dense-ish shaping: reach/grasp the next cube that still needs to
        be placed, plus a big bonus per correctly-completed pair, so partial
        progress (e.g. only the first of the two required stacks) is
        reflected in the reward even though ``_check_success`` requires
        both."""
        cubes = {"cubeA": self.cubeA, "cubeB": self.cubeB, "cubeC": self.cubeC}
        body_ids = {"cubeA": self.cubeA_body_id, "cubeB": self.cubeB_body_id, "cubeC": self.cubeC_body_id}

        pair1_done = self._pair_stacked(body_ids["cubeA"], self.cubeA, self.cubeC)  # red on blue
        pair2_done = self._pair_stacked(body_ids["cubeB"], self.cubeB, self.cubeA) if pair1_done else False

        r_stack = 0.0
        if pair1_done:
            r_stack += 1.0
        if pair2_done:
            r_stack += 1.0

        # Reach/grasp shaping for whichever cube should be moved next.
        target_name = "cubeA" if not pair1_done else "cubeB"
        target_pos = self.sim.data.body_xpos[body_ids[target_name]]
        dist = min(
            np.linalg.norm(self.sim.data.site_xpos[self.robots[0].eef_site_id[arm]] - target_pos)
            for arm in self.robots[0].arms
        )
        r_reach = (1 - np.tanh(10.0 * dist)) * 0.1
        if self._check_grasp(gripper=self.robots[0].gripper, object_geoms=cubes[target_name]):
            r_reach += 0.1

        return r_reach, r_stack

    def reward(self, action):
        r_reach, r_stack = self.staged_rewards()
        if self.reward_shaping:
            reward = r_reach + r_stack
        else:
            reward = 2.0 if r_stack >= 2.0 else 0.0
        if self.reward_scale is not None:
            reward *= self.reward_scale / 2.0
        return reward

    def _check_success(self):
        _, r_stack = self.staged_rewards()
        return r_stack >= 2.0

    # ------------------------------------------------------------------
    def _load_model(self):
        super()._load_model()
        xpos = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(xpos)

        mujoco_arena = TableArena(
            table_full_size=self.table_full_size,
            table_friction=self.table_friction,
            table_offset=self.table_offset,
        )
        mujoco_arena.set_origin([0, 0, 0])

        tex_attrib = {"type": "cube"}
        mat_attrib = {"texrepeat": "1 1", "specular": "0.4", "shininess": "0.1"}
        redwood = CustomMaterial(texture="WoodRed", tex_name="redwood", mat_name="redwood_mat", tex_attrib=tex_attrib, mat_attrib=mat_attrib)
        greenwood = CustomMaterial(texture="WoodGreen", tex_name="greenwood", mat_name="greenwood_mat", tex_attrib=tex_attrib, mat_attrib=mat_attrib)
        bluewood = CustomMaterial(texture="WoodBlue", tex_name="bluewood", mat_name="bluewood_mat", tex_attrib=tex_attrib, mat_attrib=mat_attrib)

        self.cubeA = BoxObject(  # red
            name="cubeA",
            size_min=[self.cube_length] * 3,
            size_max=[self.cube_length] * 3,
            rgba=[1, 0, 0, 1],
            material=redwood,
        )
        self.cubeB = BoxObject(  # green
            name="cubeB",
            size_min=[self.cube_length] * 3,
            size_max=[self.cube_length] * 3,
            rgba=[0, 1, 0, 1],
            material=greenwood,
        )
        self.cubeC = BoxObject(  # blue
            name="cubeC",
            size_min=[self.cube_length] * 3,
            size_max=[self.cube_length] * 3,
            rgba=[0, 0, 1, 1],
            material=bluewood,
        )
        cubes = [self.cubeA, self.cubeB, self.cubeC]

        if self.placement_initializer is not None:
            self.placement_initializer.reset()
            self.placement_initializer.add_objects(cubes)
        else:
            self.placement_initializer = UniformRandomSampler(
                name="ObjectSampler",
                mujoco_objects=cubes,
                x_range=[-0.16, 0.16],
                y_range=[-0.16, 0.16],
                rotation=None,
                ensure_object_boundary_in_range=False,
                ensure_valid_placement=True,
                reference_pos=self.table_offset,
                z_offset=0.01,
                rng=self.rng,
            )

        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=cubes,
        )

    def _setup_references(self):
        super()._setup_references()
        self.cubeA_body_id = self.sim.model.body_name2id(self.cubeA.root_body)
        self.cubeB_body_id = self.sim.model.body_name2id(self.cubeB.root_body)
        self.cubeC_body_id = self.sim.model.body_name2id(self.cubeC.root_body)

    def _reset_internal(self):
        super()._reset_internal()
        if not self.deterministic_reset:
            object_placements = self.placement_initializer.sample()
            for obj_pos, obj_quat, obj in object_placements.values():
                self.sim.data.set_joint_qpos(obj.joints[0], np.concatenate([np.array(obj_pos), np.array(obj_quat)]))

    def _setup_observables(self):
        observables = super()._setup_observables()
        if self.use_object_obs:
            modality = "object"
            body_ids = {"cubeA": self.cubeA_body_id, "cubeB": self.cubeB_body_id, "cubeC": self.cubeC_body_id}

            def _make_pos_sensor(name):
                @sensor(modality=modality)
                def _pos(obs_cache, name=name):
                    return np.array(self.sim.data.body_xpos[body_ids[name]])

                _pos.__name__ = f"{name}_pos"
                return _pos

            def _make_quat_sensor(name):
                @sensor(modality=modality)
                def _quat(obs_cache, name=name):
                    return convert_quat(np.array(self.sim.data.body_xquat[body_ids[name]]), to="xyzw")

                _quat.__name__ = f"{name}_quat"
                return _quat

            sensors = []
            for name in ("cubeA", "cubeB", "cubeC"):
                sensors.append(_make_pos_sensor(name))
                sensors.append(_make_quat_sensor(name))
            for s in sensors:
                observables[s.__name__] = Observable(name=s.__name__, sensor=s, sampling_rate=self.control_freq)
        return observables

    def visualize(self, vis_settings):
        super().visualize(vis_settings=vis_settings)
        if vis_settings["grippers"]:
            self._visualize_gripper_to_target(gripper=self.robots[0].gripper, target=self.cubeA)


class FrankaRobosuiteCubesTowerLowLevel(RobosuiteBaseEnv):
    """FrankaControlPrivilegedApi-compatible wrapper around :class:`ThreeCubeTower`.

    Exposes 3 cube slots (``primary``=red, ``secondary``=green,
    ``tertiary``=blue) matching
    ``FrankaControlPrivilegedApi._COLOR_TO_SLOT``, each with an accurate
    ``{slot}_extent`` (full side length, per ``get_object_pose``'s
    contract) -- unlike the 2-cube tasks copied from cap-x/selfcap, which
    never populate this and silently fall back to a hardcoded [0.05]*3 in
    ``get_object_pose`` (harmless for those tasks since a ~1cm placement
    height error still lands within the ``Stack`` env's contact-based
    success check, but not something to propagate into a new task).
    """

    _SUBSAMPLE_RATE = 5
    _CUBE_LENGTH = 0.02  # half-extent passed to BoxObject -> 0.04 full side length

    _BODY_NAMES = {"primary": "cubeA_main", "secondary": "cubeB_main", "tertiary": "cubeC_main"}

    def __init__(
        self,
        controller_cfg: str = "integrations/robosuite/controllers/config/robots/panda_joint_ctrl.json",
        max_steps: int = 2000,
        seed: int | None = None,
        viser_debug: bool = False,
        privileged: bool = False,
        enable_render: bool = False,
    ) -> None:
        super().__init__(
            controller_cfg=controller_cfg,
            max_steps=max_steps,
            seed=seed,
            viser_debug=False,
            privileged=privileged,
            enable_render=enable_render,
        )

        if privileged and not enable_render:
            self.render_camera_names = []
            self.robosuite_env = ThreeCubeTower(
                use_camera_obs=False, has_renderer=False, has_offscreen_renderer=False,
                camera_names=[], renderer="mujoco",
                controller_configs=load_composite_controller_config(controller=self.controller_cfg),
                horizon=max_steps, reward_shaping=True, cube_length=self._CUBE_LENGTH,
                robots=["Panda"], camera_heights=self._render_height, camera_widths=self._render_width,
            )
        elif privileged:
            self.robosuite_env = ThreeCubeTower(
                has_renderer=False, has_offscreen_renderer=True,
                camera_names=self.render_camera_names, camera_depths=True, renderer="mujoco",
                controller_configs=load_composite_controller_config(controller=self.controller_cfg),
                horizon=max_steps, reward_shaping=True, cube_length=self._CUBE_LENGTH,
                robots=["Panda"], camera_heights=self._render_height, camera_widths=self._render_width,
            )
        else:
            self.robosuite_env = ThreeCubeTower(
                has_renderer=True, has_offscreen_renderer=True,
                camera_names=self.render_camera_names, camera_depths=True, renderer="mujoco",
                controller_configs=load_composite_controller_config(controller=self.controller_cfg),
                horizon=max_steps, reward_shaping=True, cube_length=self._CUBE_LENGTH,
                robots=["Panda"], camera_heights=self._render_height, camera_widths=self._render_width,
            )

        self._init_robot_links()
        self._init_viser_debug(viser_debug)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            placement_initializer = getattr(self.robosuite_env, "placement_initializer", None)
            if placement_initializer is not None:
                placement_initializer.rng = np.random.default_rng(seed)

        self.robosuite_env.reset()
        self.robosuite_env.sim.data.qpos[6] -= np.pi

        self._step_count = 0
        self._sim_step_count = 0

        for _ in range(50):
            self.robosuite_env.sim.forward()
            self.robosuite_env.sim.step()
            self._set_gripper(1.0)

        robosuite_obs = self.robosuite_env._get_observations()
        self._current_joints = np.array(robosuite_obs["robot0_joint_pos"], dtype=np.float64)
        self._current_joints[6] -= np.pi

        obs = self.get_observation()
        self.gripper_link_wxyz_xyz = np.concatenate(
            [
                self.robosuite_env.sim.data.xquat[self.gripper_link_idx],
                self.robosuite_env.sim.data.xpos[self.gripper_link_idx],
            ]
        )

        info = {
            "task_prompt": (
                "Build a 3-cube tower in this exact bottom-to-top color order: "
                "blue cube, then red cube, then green cube. Quaternions are WXYZ. "
                "You will likely need to place the red cube on the blue cube first, "
                "then place the green cube on top of the (now-elevated) red cube."
            )
        }
        return obs, info

    def _cube_pose_dict(self, robosuite_obs: dict[str, Any]) -> dict[str, Any]:
        base_link_wxyz_xyz = np.concatenate(
            [
                self.robosuite_env.sim.data.xquat[self.base_link_idx],
                self.robosuite_env.sim.data.xpos[self.base_link_idx],
            ]
        )
        base_transform = vtf.SE3(wxyz_xyz=base_link_wxyz_xyz).inverse()
        sim = self.robosuite_env.sim

        out: dict[str, Any] = {}
        for slot, body_name in self._BODY_NAMES.items():
            body_id = sim.model.body_name2id(body_name)
            world = vtf.SE3(wxyz_xyz=np.concatenate([sim.data.xquat[body_id], sim.data.xpos[body_id]]))
            robot_base = base_transform @ world
            out[slot] = np.concatenate([robot_base.translation(), robot_base.rotation().wxyz]).astype(np.float32)
            out[f"{slot}_extent"] = np.array([2 * self._CUBE_LENGTH] * 3, dtype=np.float32)
        return out

    def compute_reward(self) -> float:
        return self.robosuite_env.reward(action=None)

    def task_completed(self) -> bool:
        return self.robosuite_env._check_success()

    def get_observation(self) -> dict[str, Any]:
        robosuite_obs = self.robosuite_env._get_observations()
        robosuite_obs["cube_poses"] = self._cube_pose_dict(robosuite_obs)
        self._process_camera_observations(robosuite_obs)
        self._compute_gripper_obs(robosuite_obs)
        return robosuite_obs


__all__ = ["ThreeCubeTower", "FrankaRobosuiteCubesTowerLowLevel"]
