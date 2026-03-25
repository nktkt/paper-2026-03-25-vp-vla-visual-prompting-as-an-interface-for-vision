"""Tests for the full VP-VLA pipeline."""

import numpy as np

from vpvla.controller import SimulatedController
from vpvla.pipeline import VPVLAPipeline
from vpvla.planner import SimulatedPlanner
from vpvla.types import BoundingBox, GripperState, Observation, Point2D


class TestSimulatedPlanner:
    def test_decompose_pick_and_place(self) -> None:
        """Should decompose pick-and-place instructions."""
        planner = SimulatedPlanner()
        subtasks = planner.decompose_task("pick up the bottle, place it on the plate")
        assert len(subtasks) == 2
        assert subtasks[0].primitive == "pick"
        assert "bottle" in (subtasks[0].target_object or "")
        assert subtasks[1].primitive == "place"
        assert "plate" in (subtasks[1].target_location or "")

    def test_decompose_pick_only(self) -> None:
        planner = SimulatedPlanner()
        subtasks = planner.decompose_task("pick up the red egg")
        assert len(subtasks) == 1
        assert subtasks[0].primitive == "pick"

    def test_generate_crosshair_prompt(self) -> None:
        planner = SimulatedPlanner(
            object_locations={"bottle": Point2D(100, 80)},
            seed=42,
        )
        subtasks = planner.decompose_task("pick up the bottle")
        obs = Observation(images=[np.zeros((224, 224, 3), dtype=np.uint8)])
        output = planner.generate_prompt(obs, subtasks[0])
        assert output.visual_prompt.crosshair is not None
        assert output.visual_prompt.crosshair.x == 100
        assert output.visual_prompt.crosshair.y == 80
        assert output.visual_prompt_image.shape == (224, 224, 3)

    def test_generate_bbox_prompt(self) -> None:
        planner = SimulatedPlanner(
            location_boxes={"plate": BoundingBox(60, 60, 160, 160)},
            seed=42,
        )
        subtasks = planner.decompose_task("pick up the cup, place it on the plate")
        obs = Observation(images=[np.zeros((224, 224, 3), dtype=np.uint8)])
        output = planner.generate_prompt(obs, subtasks[1])
        assert output.visual_prompt.bbox is not None
        assert output.visual_prompt.bbox.x1 == 60


class TestSimulatedController:
    def test_predict_action_chunk(self) -> None:
        controller = SimulatedController(action_dim=7, chunk_size=16, seed=42)
        obs = Observation(images=[np.zeros((224, 224, 3), dtype=np.uint8)])
        prompt = np.zeros((224, 224, 3), dtype=np.uint8)
        prompt[100:120, 100:120] = (255, 0, 0)  # Red crosshair area
        output = controller.predict("pick up bottle", obs, prompt)
        assert output.action_chunk.chunk_size == 16
        assert output.action_chunk.actions[0].shape == (7,)

    def test_blank_prompt_centered_actions(self) -> None:
        """Blank prompt should result in near-zero directional actions."""
        controller = SimulatedController(action_dim=7, chunk_size=4, seed=42)
        obs = Observation(images=[np.zeros((224, 224, 3), dtype=np.uint8)])
        prompt = np.zeros((224, 224, 3), dtype=np.uint8)
        output = controller.predict("test", obs, prompt)
        # Actions should be near zero (only noise)
        for action in output.action_chunk.actions:
            assert np.all(np.abs(action[:2]) < 0.1)


class TestVPVLAPipeline:
    def _make_pipeline(self) -> VPVLAPipeline:
        planner = SimulatedPlanner(
            object_locations={"bottle": Point2D(100, 80)},
            location_boxes={"plate": BoundingBox(60, 60, 160, 160)},
            seed=42,
        )
        controller = SimulatedController(action_dim=7, chunk_size=8, seed=42)
        return VPVLAPipeline(planner, controller)

    def test_first_step_invokes_planner(self) -> None:
        pipeline = self._make_pipeline()
        pipeline.reset("pick up the bottle, place it on the plate")
        obs = Observation(
            images=[np.zeros((224, 224, 3), dtype=np.uint8)],
            gripper_state=GripperState.OPEN,
        )
        result = pipeline.step(obs)
        assert result.planner_invoked
        assert result.event_detected
        assert result.current_subtask is not None
        assert result.current_subtask.primitive == "pick"
        assert result.action_chunk.chunk_size == 8

    def test_no_event_no_planner(self) -> None:
        """Without gripper change, planner should not be invoked."""
        pipeline = self._make_pipeline()
        pipeline.reset("pick up the bottle, place it on the plate")
        obs = Observation(
            images=[np.zeros((224, 224, 3), dtype=np.uint8)],
            gripper_state=GripperState.OPEN,
        )
        pipeline.step(obs)  # First step
        result = pipeline.step(obs)  # Same state
        assert not result.planner_invoked
        assert not result.event_detected

    def test_gripper_change_triggers_subtask_advance(self) -> None:
        """Gripper state change should advance to next subtask."""
        pipeline = self._make_pipeline()
        pipeline.reset("pick up the bottle, place it on the plate")

        obs_open = Observation(
            images=[np.zeros((224, 224, 3), dtype=np.uint8)],
            gripper_state=GripperState.OPEN,
        )
        obs_closed = Observation(
            images=[np.zeros((224, 224, 3), dtype=np.uint8)],
            gripper_state=GripperState.CLOSED,
        )

        # Step 1: First step (pick subtask)
        result1 = pipeline.step(obs_open)
        assert result1.current_subtask is not None
        assert result1.current_subtask.primitive == "pick"

        # Step 2: Same state (no change)
        pipeline.step(obs_open)

        # Step 3: Gripper closes -> event -> advance to place
        result3 = pipeline.step(obs_closed)
        assert result3.event_detected
        assert result3.planner_invoked
        assert result3.current_subtask is not None
        assert result3.current_subtask.primitive == "place"

    def test_visual_prompt_image_persists(self) -> None:
        """Visual prompt image should persist between steps."""
        pipeline = self._make_pipeline()
        pipeline.reset("pick up the bottle")
        obs = Observation(
            images=[np.zeros((224, 224, 3), dtype=np.uint8)],
            gripper_state=GripperState.OPEN,
        )
        result1 = pipeline.step(obs)
        result2 = pipeline.step(obs)
        # Both steps should have a visual prompt image
        assert result1.visual_prompt_image is not None
        assert result2.visual_prompt_image is not None
        np.testing.assert_array_equal(result1.visual_prompt_image, result2.visual_prompt_image)

    def test_reset_clears_state(self) -> None:
        pipeline = self._make_pipeline()
        pipeline.reset("pick up the bottle")
        obs = Observation(
            images=[np.zeros((224, 224, 3), dtype=np.uint8)],
            gripper_state=GripperState.OPEN,
        )
        pipeline.step(obs)
        pipeline.reset("pick up the cup")
        assert pipeline.state.step_count == 0
        assert pipeline.state.current_subtask_idx == 0
