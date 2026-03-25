"""System 1 Controller (Section 3.3).

The low-level controller generates precise sensorimotor trajectories
conditioned on visual prompts from the System 2 Planner.

    a_t = pi_theta(l, o_t, I_vp^t) = h_psi(f_omega(l, o_t, I_vp^t))

where f_omega is the VLM backbone and h_psi is the action decoder.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from vpvla.types import ActionChunk, ControllerOutput, Image, Observation


class System1Controller(ABC):
    """Abstract System 1 Controller interface.

    A VLA policy that takes language instruction, visual observations,
    and visual prompt images to produce action chunks.
    """

    @abstractmethod
    def predict(
        self,
        instruction: str,
        observation: Observation,
        visual_prompt_image: Image,
    ) -> ControllerOutput:
        """Predict an action chunk given observations and visual prompts (Eq. 5-6).

        Args:
            instruction: Language instruction (or current subtask description).
            observation: Current visual observation from cameras.
            visual_prompt_image: Visual prompt image I_vp^t from the planner.

        Returns:
            ControllerOutput with action chunk and optional grounding prediction.
        """


class SimulatedController(System1Controller):
    """Simulated System 1 Controller for testing.

    Generates synthetic actions that move toward the visual prompt location.
    """

    def __init__(
        self,
        action_dim: int = 7,
        chunk_size: int = 16,
        seed: int | None = None,
    ) -> None:
        """Initialize the simulated controller.

        Args:
            action_dim: Dimensionality of action space (default 7: 6DOF + gripper).
            chunk_size: Number of actions per chunk.
            seed: Random seed.
        """
        self._action_dim = action_dim
        self._chunk_size = chunk_size
        self._rng = np.random.default_rng(seed)

    def predict(
        self,
        instruction: str,
        observation: Observation,
        visual_prompt_image: Image,
    ) -> ControllerOutput:
        """Generate simulated actions influenced by visual prompt location."""
        # Find the centroid of non-black pixels in the prompt image
        prompt_mask = np.any(visual_prompt_image > 0, axis=-1)
        prompt_pixels = np.argwhere(prompt_mask)

        if len(prompt_pixels) > 0:
            centroid_y = float(np.mean(prompt_pixels[:, 0]))
            centroid_x = float(np.mean(prompt_pixels[:, 1]))
            h, w = visual_prompt_image.shape[:2]
            # Normalize to [-1, 1]
            norm_x = (centroid_x / w) * 2.0 - 1.0
            norm_y = (centroid_y / h) * 2.0 - 1.0
        else:
            norm_x, norm_y = 0.0, 0.0

        # Generate action chunk that moves toward the prompt target
        actions = []
        for i in range(self._chunk_size):
            # Decay factor: actions become smaller as the chunk progresses
            decay = 1.0 - (i / self._chunk_size) * 0.5
            action = np.zeros(self._action_dim)
            action[0] = norm_x * 0.1 * decay  # x movement
            action[1] = norm_y * 0.1 * decay  # y movement
            action[2] = -0.05 * decay  # z movement (approach)
            # Add small noise
            action += self._rng.standard_normal(self._action_dim) * 0.01
            actions.append(action)

        return ControllerOutput(
            action_chunk=ActionChunk(actions=actions),
        )
