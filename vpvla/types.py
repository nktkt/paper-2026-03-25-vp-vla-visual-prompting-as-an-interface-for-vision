"""Data types for the VP-VLA framework."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import numpy.typing as npt

# Image: (H, W, 3) uint8 RGB
Image = npt.NDArray[np.uint8]

# Action vector: typically 7-DoF (6 DOF + gripper)
ActionVector = Any  # NDArray - using Any to avoid covariance issues with list[ActionVector]


class GripperState(Enum):
    """Gripper open/close state."""

    OPEN = 0
    CLOSED = 1


class PromptType(Enum):
    """Type of visual prompt overlay."""

    CROSSHAIR = "crosshair"  # Interaction anchor for target objects
    BOUNDING_BOX = "bounding_box"  # Spatial constraint for placement regions


@dataclass
class Point2D:
    """A 2D point in image coordinates."""

    x: int
    y: int


@dataclass
class BoundingBox:
    """Axis-aligned bounding box in image coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def center(self) -> Point2D:
        return Point2D((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1


@dataclass
class VisualPrompt:
    """A visual prompt to overlay on an observation image.

    For 'pick' primitives: crosshair at object centroid.
    For 'place' primitives: bounding box at target region.
    """

    prompt_type: PromptType
    crosshair: Point2D | None = None  # For CROSSHAIR type
    bbox: BoundingBox | None = None  # For BOUNDING_BOX type


@dataclass
class SubTask:
    """An atomic subtask from task decomposition."""

    description: str
    target_object: str | None = None  # e.g., "wine", "red egg"
    target_location: str | None = None  # e.g., "cabinet", "plate"
    primitive: str = ""  # e.g., "pick", "place", "close"


@dataclass
class Observation:
    """A timestep observation from the robot."""

    images: list[Image]  # Camera images (overhead, wrist, etc.)
    gripper_state: GripperState = GripperState.OPEN
    timestep: int = 0


@dataclass
class ActionChunk:
    """A sequence of actions (action chunk) for smooth execution."""

    actions: list[ActionVector] = field(default_factory=list)

    @property
    def chunk_size(self) -> int:
        return len(self.actions)


@dataclass
class PlannerOutput:
    """Output from the System 2 Planner."""

    current_subtask: SubTask
    visual_prompt: VisualPrompt
    visual_prompt_image: Image  # The rendered prompt overlay image
    subtask_index: int = 0
    total_subtasks: int = 1


@dataclass
class ControllerOutput:
    """Output from the System 1 Controller."""

    action_chunk: ActionChunk
    grounding_prediction: Point2D | BoundingBox | None = None


@dataclass
class PipelineState:
    """Internal state of the VP-VLA pipeline."""

    subtask_list: list[SubTask] = field(default_factory=list)
    current_subtask_idx: int = 0
    previous_gripper_state: GripperState = GripperState.OPEN
    current_visual_prompt_image: Image | None = None
    step_count: int = 0
