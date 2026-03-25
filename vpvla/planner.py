"""System 2 Planner (Section 3.2).

The high-level planner performs deliberative reasoning through:
1. Event-driven task decomposition (Eq. 2-3)
2. Visual prompt generation (Eq. 4)

In a real system, this uses a VLM (Qwen3-VL-4B) for semantic reasoning
and SAM3 for spatial grounding. We provide abstract interfaces and
a simulated implementation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from vpvla.types import (
    BoundingBox,
    Observation,
    PlannerOutput,
    Point2D,
    PromptType,
    SubTask,
    VisualPrompt,
)
from vpvla.visual_prompts import render_visual_prompt


class System2Planner(ABC):
    """Abstract System 2 Planner interface.

    Decomposes instructions into subtasks and generates visual prompts.
    """

    @abstractmethod
    def decompose_task(self, instruction: str) -> list[SubTask]:
        """Decompose a high-level instruction into atomic subtasks (Eq. 3).

        Args:
            instruction: The high-level language instruction.

        Returns:
            Ordered list of atomic subtasks.
        """

    @abstractmethod
    def generate_prompt(
        self,
        observation: Observation,
        subtask: SubTask,
    ) -> PlannerOutput:
        """Generate visual prompts for the current subtask (Eq. 4).

        Uses semantic reasoning to identify entities and spatial grounding
        to produce visual overlays.

        Args:
            observation: Current visual observation.
            subtask: The current subtask to execute.

        Returns:
            PlannerOutput with visual prompt and prompt image.
        """


class SimulatedPlanner(System2Planner):
    """Simulated System 2 Planner for testing.

    Uses rule-based task decomposition and predetermined object locations.
    """

    def __init__(
        self,
        object_locations: dict[str, Point2D] | None = None,
        location_boxes: dict[str, BoundingBox] | None = None,
        image_height: int = 224,
        image_width: int = 224,
        seed: int | None = None,
    ) -> None:
        self._object_locations = object_locations or {}
        self._location_boxes = location_boxes or {}
        self._image_height = image_height
        self._image_width = image_width
        self._rng = np.random.default_rng(seed)

    def decompose_task(self, instruction: str) -> list[SubTask]:
        """Rule-based task decomposition.

        Parses instructions like "pick up the X, place it on Y"
        into pick and place subtasks.
        """
        instruction_lower = instruction.lower()
        subtasks: list[SubTask] = []

        # Simple pattern matching for pick-and-place instructions
        if "pick" in instruction_lower and "place" in instruction_lower:
            # Extract object and location from instruction
            parts = instruction_lower.split(",")
            obj_name = self._extract_after(parts[0], "pick up the", "pick the", "pick")
            loc_name = self._extract_after(
                parts[-1] if len(parts) > 1 else parts[0],
                "place it on the",
                "place it in the",
                "place it on",
                "place it in",
                "place on",
                "place in",
                "place",
            )

            subtasks.append(
                SubTask(
                    description=f"pick up {obj_name}",
                    target_object=obj_name.strip(),
                    primitive="pick",
                )
            )
            subtasks.append(
                SubTask(
                    description=f"place on {loc_name}",
                    target_location=loc_name.strip(),
                    primitive="place",
                )
            )
        elif "pick" in instruction_lower:
            obj_name = self._extract_after(instruction_lower, "pick up the", "pick the", "pick")
            subtasks.append(
                SubTask(
                    description=f"pick up {obj_name}",
                    target_object=obj_name.strip(),
                    primitive="pick",
                )
            )
        else:
            # Fallback: single subtask
            subtasks.append(
                SubTask(
                    description=instruction,
                    primitive="execute",
                )
            )

        return subtasks

    def generate_prompt(
        self,
        observation: Observation,
        subtask: SubTask,
    ) -> PlannerOutput:
        """Generate visual prompts from predetermined locations."""
        h, w = self._image_height, self._image_width

        if subtask.primitive == "pick" and subtask.target_object:
            # Generate crosshair at object location
            if subtask.target_object in self._object_locations:
                center = self._object_locations[subtask.target_object]
            else:
                # Random location if object not pre-registered
                center = Point2D(
                    int(self._rng.integers(20, w - 20)),
                    int(self._rng.integers(20, h - 20)),
                )
            prompt = VisualPrompt(
                prompt_type=PromptType.CROSSHAIR,
                crosshair=center,
            )
        elif subtask.primitive == "place" and subtask.target_location:
            # Generate bounding box at target location
            if subtask.target_location in self._location_boxes:
                bbox = self._location_boxes[subtask.target_location]
            else:
                cx = int(self._rng.integers(40, w - 40))
                cy = int(self._rng.integers(40, h - 40))
                bbox = BoundingBox(cx - 30, cy - 30, cx + 30, cy + 30)
            prompt = VisualPrompt(
                prompt_type=PromptType.BOUNDING_BOX,
                bbox=bbox,
            )
        else:
            # Default: crosshair at image center
            prompt = VisualPrompt(
                prompt_type=PromptType.CROSSHAIR,
                crosshair=Point2D(w // 2, h // 2),
            )

        prompt_image = render_visual_prompt(prompt, h, w)

        return PlannerOutput(
            current_subtask=subtask,
            visual_prompt=prompt,
            visual_prompt_image=prompt_image,
        )

    @staticmethod
    def _extract_after(text: str, *prefixes: str) -> str:
        """Extract text after the first matching prefix."""
        for prefix in prefixes:
            idx = text.find(prefix)
            if idx >= 0:
                return text[idx + len(prefix) :].strip()
        return text.strip()
