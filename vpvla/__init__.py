"""VP-VLA: Visual Prompting as an Interface for Vision-Language-Action Models.

An unofficial implementation of the VP-VLA framework (arXiv: 2603.22003).
"""

from vpvla.controller import SimulatedController, System1Controller
from vpvla.event_detector import EventDetector
from vpvla.losses import (
    action_loss,
    bin_to_coordinate,
    coordinate_to_bin,
    grounding_loss_bbox,
    grounding_loss_crosshair,
    total_loss,
)
from vpvla.pipeline import PipelineStepResult, VPVLAPipeline
from vpvla.planner import SimulatedPlanner, System2Planner
from vpvla.types import (
    ActionChunk,
    BoundingBox,
    ControllerOutput,
    GripperState,
    Image,
    Observation,
    PipelineState,
    PlannerOutput,
    Point2D,
    PromptType,
    SubTask,
    VisualPrompt,
)
from vpvla.visual_prompts import (
    create_blank_prompt_image,
    overlay_prompt_on_observation,
    render_bounding_box,
    render_crosshair,
    render_visual_prompt,
)

__all__ = [
    "ActionChunk",
    "BoundingBox",
    "ControllerOutput",
    "EventDetector",
    "GripperState",
    "Image",
    "Observation",
    "PipelineState",
    "PipelineStepResult",
    "PlannerOutput",
    "Point2D",
    "PromptType",
    "SimulatedController",
    "SimulatedPlanner",
    "SubTask",
    "System1Controller",
    "System2Planner",
    "VPVLAPipeline",
    "VisualPrompt",
    "action_loss",
    "bin_to_coordinate",
    "coordinate_to_bin",
    "create_blank_prompt_image",
    "grounding_loss_bbox",
    "grounding_loss_crosshair",
    "overlay_prompt_on_observation",
    "render_bounding_box",
    "render_crosshair",
    "render_visual_prompt",
    "total_loss",
]
