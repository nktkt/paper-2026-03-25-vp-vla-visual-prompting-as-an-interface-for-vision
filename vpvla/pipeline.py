"""Full VP-VLA pipeline orchestration (Section 3).

Combines the System 2 Planner and System 1 Controller with event-driven
task decomposition for end-to-end robotic manipulation.

Pipeline flow at each timestep:
1. Event detection: check if gripper state changed
2. If event detected: invoke System 2 Planner to update visual prompts
3. System 1 Controller: generate actions conditioned on visual prompts
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vpvla.controller import System1Controller
from vpvla.event_detector import EventDetector
from vpvla.planner import System2Planner
from vpvla.types import (
    ActionChunk,
    Image,
    Observation,
    PipelineState,
    PlannerOutput,
    SubTask,
)


@dataclass
class PipelineStepResult:
    """Result of a single pipeline step."""

    action_chunk: ActionChunk
    event_detected: bool
    planner_invoked: bool
    planner_output: PlannerOutput | None
    current_subtask: SubTask | None
    visual_prompt_image: Image | None


class VPVLAPipeline:
    """VP-VLA dual-system pipeline.

    Orchestrates the System 2 Planner (high-level reasoning) and
    System 1 Controller (low-level execution) with event-driven
    invocation of the planner.
    """

    def __init__(
        self,
        planner: System2Planner,
        controller: System1Controller,
        trigger_on_first_step: bool = True,
    ) -> None:
        """Initialize the pipeline.

        Args:
            planner: System 2 Planner for task decomposition and prompt generation.
            controller: System 1 Controller for action prediction.
            trigger_on_first_step: Whether to invoke planner on the first step.
        """
        self.planner = planner
        self.controller = controller
        self._event_detector = EventDetector(trigger_on_first_step=trigger_on_first_step)
        self._state = PipelineState()
        self._instruction: str = ""
        self._initialized = False

    def reset(self, instruction: str) -> None:
        """Reset the pipeline for a new episode.

        Args:
            instruction: The high-level language instruction for the task.
        """
        self._instruction = instruction
        self._event_detector.reset()
        self._state = PipelineState()
        self._initialized = False

        # Decompose task into subtasks
        self._state.subtask_list = self.planner.decompose_task(instruction)
        self._state.current_subtask_idx = 0

    def step(self, observation: Observation) -> PipelineStepResult:
        """Process a single timestep.

        Args:
            observation: Current visual observation from the robot.

        Returns:
            PipelineStepResult with actions and metadata.
        """
        if not self._instruction:
            raise RuntimeError("Pipeline not initialized. Call reset() first.")

        self._state.step_count += 1

        # Step 1: Event detection (Eq. 2)
        event_detected = self._event_detector.detect(observation.gripper_state)

        # Step 2: Invoke planner if event detected
        planner_output = None
        planner_invoked = False

        if event_detected or not self._initialized:
            planner_invoked = True
            self._initialized = True

            # Advance subtask on non-first events
            if event_detected and self._state.step_count > 1:
                if self._state.current_subtask_idx < len(self._state.subtask_list) - 1:
                    self._state.current_subtask_idx += 1

            # Get current subtask
            current_subtask = self._get_current_subtask()
            if current_subtask is not None:
                planner_output = self.planner.generate_prompt(observation, current_subtask)
                planner_output.subtask_index = self._state.current_subtask_idx
                planner_output.total_subtasks = len(self._state.subtask_list)
                self._state.current_visual_prompt_image = planner_output.visual_prompt_image

        # Step 3: Controller generates actions (Eq. 5-6)
        prompt_image = self._state.current_visual_prompt_image
        if prompt_image is None:
            # Fallback: blank image if no prompt yet
            h, w = observation.images[0].shape[:2] if observation.images else (224, 224)
            prompt_image = np.zeros((h, w, 3), dtype=np.uint8)

        controller_output = self.controller.predict(
            instruction=self._get_subtask_description(),
            observation=observation,
            visual_prompt_image=prompt_image,
        )

        return PipelineStepResult(
            action_chunk=controller_output.action_chunk,
            event_detected=event_detected,
            planner_invoked=planner_invoked,
            planner_output=planner_output,
            current_subtask=self._get_current_subtask(),
            visual_prompt_image=self._state.current_visual_prompt_image,
        )

    def _get_current_subtask(self) -> SubTask | None:
        """Get the current subtask from the decomposition."""
        if not self._state.subtask_list:
            return None
        idx = min(self._state.current_subtask_idx, len(self._state.subtask_list) - 1)
        return self._state.subtask_list[idx]

    def _get_subtask_description(self) -> str:
        """Get the description of the current subtask."""
        subtask = self._get_current_subtask()
        if subtask is not None:
            return subtask.description
        return self._instruction

    @property
    def state(self) -> PipelineState:
        """Current pipeline state."""
        return self._state
