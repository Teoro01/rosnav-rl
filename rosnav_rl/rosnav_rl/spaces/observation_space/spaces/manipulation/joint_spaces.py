"""Arm joint-state observation spaces."""

from typing import Any

import numpy as np
from gymnasium import spaces

from rosnav_rl.observations.utils.types import JointStates
from rosnav_rl.spaces.observation_space.observation_space_factory import SpaceFactory
from rosnav_rl.spaces.observation_space.space_categories import SpaceCategory

from ..base_observation_space import BaseObservationSpace


@SpaceFactory.register(auto_name=True, category=SpaceCategory.MANIPULATION)
class ArmJointPositionSpace(BaseObservationSpace):
    name = "ArmJointPositionSpace"
    requires = {"joint_states", JointStates}

    def __init__(
        self,
        arm_joint_names: list[str],
        arm_position_limits: list[tuple[float, float]],
        *args: Any,
        **kwargs: Any,
        ) -> None:
        self._joint_names = list(arm_joint_names)
        self._limits = np.asarray(arm_position_limits, dtype=np.float32)
        super().__init__(*args, **kwargs)

    def get_gym_space(self) -> spaces.Box:
        pass

    @BaseObservationSpace.apply_normalization
    def encode_observation(self, joint_states: JointStates, *args: Any, **kwargs: Any) -> np.ndarray:
        pass


@SpaceFactory.register(auto_name=True, category=SpaceCategory.MANIPULATION)
class ArmJointVelocitySpace(BaseObservationSpace):
    name = "ArmJointVelocitySpace"
    requires = {"joint_states", JointStates}

    def __init__(
        self,
        arm_joint_names: list[str],
        arm_velocity_limits: list[float],
        *args: Any,
        **kwargs: Any,
        ) -> None:
        self._joint_names = list(arm_joint_names)
        self._limits = np.asarray(arm_velocity_limits, dtype=np.float32)
        super().__init__(*args, **kwargs)

    def get_gym_space(self) -> spaces.Box:
        pass

    @BaseObservationSpace.apply_normalization
    def encode_observation(self, joint_states: JointStates, *args: Any, **kwargs: Any) -> np.ndarray:
        pass
