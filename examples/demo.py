"""End-to-end demonstration of the VP-VLA framework.

Demonstrates:
1. Visual prompt generation (crosshairs and bounding boxes)
2. Event-driven task decomposition
3. Full pipeline execution with simulated models
4. Training loss computation
"""

from __future__ import annotations

import numpy as np

from vpvla import (
    BoundingBox,
    EventDetector,
    GripperState,
    Observation,
    Point2D,
    SimulatedController,
    SimulatedPlanner,
    VPVLAPipeline,
    action_loss,
    coordinate_to_bin,
    grounding_loss_crosshair,
    render_bounding_box,
    render_crosshair,
    total_loss,
)


def demo_visual_prompts() -> None:
    """Demonstrate visual prompt rendering."""
    print("=" * 70)
    print("1. VISUAL PROMPT GENERATION")
    print("=" * 70)

    # Create a synthetic observation image (gray background)
    obs = np.full((224, 224, 3), 128, dtype=np.uint8)

    # Render crosshair for target object
    crosshair_img = render_crosshair(obs, Point2D(100, 80), color=(255, 0, 0))
    crosshair_pixels = np.sum(np.any(crosshair_img != obs, axis=-1))
    print(f"\n  Crosshair at (100, 80): {crosshair_pixels} pixels modified")

    # Render bounding box for target location
    bbox_img = render_bounding_box(obs, BoundingBox(60, 60, 180, 160), color=(0, 255, 0))
    bbox_pixels = np.sum(np.any(bbox_img != obs, axis=-1))
    print(f"  Bounding box [60,60,180,160]: {bbox_pixels} pixels modified")

    print("  Visual prompts are rendered on separate images (not direct overlay)")
    print("  Crosshair = interaction anchor for 'pick' primitives")
    print("  BBox = spatial constraint for 'place' primitives")


def demo_event_detection() -> None:
    """Demonstrate event-driven transition detection."""
    print("\n" + "=" * 70)
    print("2. EVENT-DRIVEN TASK DECOMPOSITION")
    print("=" * 70)

    detector = EventDetector(trigger_on_first_step=True)

    # Simulate a pick-and-place episode
    gripper_sequence = [
        GripperState.OPEN,  # t=0: start (event: first step)
        GripperState.OPEN,  # t=1: approaching object
        GripperState.OPEN,  # t=2: reaching
        GripperState.CLOSED,  # t=3: grasped! (event: state change)
        GripperState.CLOSED,  # t=4: lifting
        GripperState.CLOSED,  # t=5: moving to target
        GripperState.OPEN,  # t=6: released! (event: state change)
        GripperState.OPEN,  # t=7: retreating
    ]

    print("\n  Timestep | Gripper  | Event | Action")
    print("  " + "-" * 48)
    for t, state in enumerate(gripper_sequence):
        event = detector.detect(state)
        action = "Invoke planner" if event else "Continue"
        print(f"  t={t:<6d} | {state.name:<8s} | {str(event):<5s} | {action}")

    print("\n  Total events detected: 3 (first step + 2 gripper transitions)")
    print("  Planner only invoked at event frames -> reduced overhead")


def demo_pipeline() -> None:
    """Demonstrate the full VP-VLA pipeline."""
    print("\n" + "=" * 70)
    print("3. FULL VP-VLA PIPELINE EXECUTION")
    print("=" * 70)

    # Setup: define known object and location positions
    planner = SimulatedPlanner(
        object_locations={"bottle": Point2D(80, 60)},
        location_boxes={"cabinet": BoundingBox(140, 100, 200, 180)},
        seed=42,
    )
    controller = SimulatedController(action_dim=7, chunk_size=8, seed=42)
    pipeline = VPVLAPipeline(planner, controller)

    instruction = "pick up the bottle, place it in the cabinet"
    pipeline.reset(instruction)

    print(f"\n  Instruction: '{instruction}'")
    print(f"  Subtasks: {[s.description for s in pipeline.state.subtask_list]}")

    # Simulate episode
    gripper_states = [
        GripperState.OPEN,
        GripperState.OPEN,
        GripperState.CLOSED,  # Grasp event
        GripperState.CLOSED,
        GripperState.OPEN,  # Release event
        GripperState.OPEN,
    ]

    header = "Step |  Gripper | Event |  Planner | Subtask                   | Actions"
    print(f"\n  {header}")
    print("  " + "-" * 75)

    for t, gs in enumerate(gripper_states):
        obs = Observation(
            images=[np.full((224, 224, 3), 128, dtype=np.uint8)],
            gripper_state=gs,
            timestep=t,
        )
        result = pipeline.step(obs)
        subtask_desc = result.current_subtask.description if result.current_subtask else "N/A"
        print(
            f"  t={t:<2d}  | {gs.name:>8s} | {str(result.event_detected):>5s} | "
            f"{str(result.planner_invoked):>8s} | {subtask_desc:<25s} | "
            f"{result.action_chunk.chunk_size:>7d}"
        )


def demo_losses() -> None:
    """Demonstrate training loss computation."""
    print("\n" + "=" * 70)
    print("4. TRAINING LOSS COMPUTATION")
    print("=" * 70)

    rng = np.random.default_rng(42)

    # Grounding loss: crosshair prediction
    target_x, target_y = 100.0, 80.0
    target_bin_x = coordinate_to_bin(target_x, 224, 1000)
    target_bin_y = coordinate_to_bin(target_y, 224, 1000)

    # Good prediction: high logit at target
    good_logits_x = np.full(1000, -5.0)
    good_logits_x[target_bin_x] = 10.0
    good_logits_y = np.full(1000, -5.0)
    good_logits_y[target_bin_y] = 10.0
    good_grounding = grounding_loss_crosshair(
        good_logits_x, good_logits_y, target_x, target_y, 224, 224
    )

    # Bad prediction: uniform logits
    bad_logits_x = rng.standard_normal(1000)
    bad_logits_y = rng.standard_normal(1000)
    bad_grounding = grounding_loss_crosshair(
        bad_logits_x, bad_logits_y, target_x, target_y, 224, 224
    )

    print(f"\n  Grounding loss (good prediction): {good_grounding:.4f}")
    print(f"  Grounding loss (random prediction): {bad_grounding:.4f}")

    # Action loss
    pred_actions = rng.standard_normal((16, 7)) * 0.1
    target_actions = pred_actions + rng.standard_normal((16, 7)) * 0.01  # Small perturbation
    l_action = action_loss(pred_actions, target_actions)
    print(f"\n  Action loss (L1): {l_action:.4f}")

    # Combined loss (Eq. 7)
    lambda_coeff = 0.1
    l_event = total_loss(l_action, good_grounding, is_event_frame=True, lambda_coeff=lambda_coeff)
    l_normal = total_loss(l_action, good_grounding, is_event_frame=False, lambda_coeff=lambda_coeff)

    print(f"\n  Total loss (event frame):     {l_event:.4f}")
    print(f"  Total loss (non-event frame): {l_normal:.4f}")
    print(f"  Lambda coefficient: {lambda_coeff}")
    print("  Grounding loss applied only at event frames (Eq. 7)")


def main() -> None:
    """Run all demonstrations."""
    print("VP-VLA: Visual Prompting as an Interface for")
    print("Vision-Language-Action Models")
    print("(Unofficial Implementation - Demo with Simulated Models)")

    demo_visual_prompts()
    demo_event_detection()
    demo_pipeline()
    demo_losses()

    print("\n" + "=" * 70)
    print("DEMO COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
