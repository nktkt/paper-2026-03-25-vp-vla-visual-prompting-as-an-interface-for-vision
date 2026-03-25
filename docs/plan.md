# VP-VLA Implementation Plan

## Summary

**Paper**: VP-VLA: Visual Prompting as an Interface for Vision-Language-Action Models
**Paper ID**: 2603.22003

VP-VLA is a dual-system framework for robotic manipulation that decouples high-level reasoning from low-level control via structured visual prompts. The key insight is that overlaying explicit spatial cues (crosshairs for target objects, bounding boxes for placement regions) onto visual observations transforms the VLA's task from "interpreting intent" to "visuomotor tracking."

**Core Components**:
1. **System 2 Planner**: Event-driven task decomposition using a VLM + segmentation model to produce visual prompt images
2. **System 1 Controller**: VLA policy conditioned on visual prompts with auxiliary grounding loss
3. **Visual Prompts**: Crosshairs (interaction anchors) and bounding boxes (spatial constraints) overlaid on observations
4. **Training Objective**: L_total = L_action(θ) + λ * 1_event * L_grounding(ω)

## MVP Scope

### In scope
- Visual prompt generation: crosshair rendering at object centroids, bounding box rendering for placement regions
- Visual prompt overlay on observation images
- Event-driven task decomposition logic (gripper state change detection, Eq. 2)
- System 2 Planner interface with simulated VLM + segmentation
- System 1 Controller interface with action decoder
- Grounding loss: cross-entropy over N=1000 discretized spatial bins
- Action loss: L1 loss for action prediction
- Combined training loss (Eq. 7) with λ balancing
- Full pipeline orchestration: event detection → planner → visual prompt → controller
- Simulated models for testing

### Out of scope
- Actual Qwen3-VL-4B inference
- Actual SAM3 segmentation
- Real robot datasets (RoboCasa, SimplerEnv, BridgeDataV2)
- Training on GPU clusters
- Real robot execution
- OpenVLA-OFT / starVLA codebase integration

## Architecture

```
vpvla/
  __init__.py              - Package exports
  types.py                 - Data classes (Observation, Action, VisualPrompt, etc.)
  visual_prompts.py        - Crosshair/bounding box rendering and overlay
  event_detector.py        - Event-driven transition detection (Eq. 2)
  planner.py               - System 2 Planner: task decomposition + prompt generation
  controller.py            - System 1 Controller: VLA policy with visual prompts
  losses.py                - Grounding loss (CE) + action loss (L1) + combined loss (Eq. 7)
  pipeline.py              - Full VP-VLA pipeline orchestration
```

## File Plan

| File | Purpose |
|------|---------|
| `vpvla/types.py` | Observation, Action, VisualPrompt, GripperState, SubTask, etc. |
| `vpvla/visual_prompts.py` | render_crosshair, render_bbox, overlay_prompts |
| `vpvla/event_detector.py` | EventDetector: gripper state change detection |
| `vpvla/planner.py` | System2Planner: task decomposition + entity extraction + visual prompt generation |
| `vpvla/controller.py` | System1Controller: VLA policy conditioned on visual prompts |
| `vpvla/losses.py` | grounding_loss, action_loss, total_loss |
| `vpvla/pipeline.py` | VPVLAPipeline: full dual-system orchestration |
| `tests/test_visual_prompts.py` | Tests for rendering and overlay |
| `tests/test_event_detector.py` | Tests for event detection |
| `tests/test_losses.py` | Tests for loss computation |
| `tests/test_pipeline.py` | Tests for pipeline orchestration |
| `examples/demo.py` | End-to-end demonstration |

## Test Plan

1. **Visual prompts**: Crosshair rendering at known coordinates, bbox rendering, overlay compositing, edge cases (out-of-bounds)
2. **Event detection**: Gripper state transitions, no-change detection, epsilon threshold
3. **Losses**: Grounding CE loss with known bin targets, L1 action loss, combined loss with lambda weighting
4. **Pipeline**: Event-triggered planner invocation, visual prompt flow, controller action generation

## Risks

- Simulated VLM/segmentation may not capture real model behavior
- Visual prompt rendering quality depends on image resolution assumptions
- Grounding loss discretization (N=1000 bins) is a simplification of the actual VLM tokenization

## Explicit Non-Goals

- Reproducing Table 1/2/3/4/5 benchmark results
- Training or fine-tuning any models
- Real robot integration
- SAM3 or Qwen3-VL integration
- starVLA / OpenVLA-OFT codebase compatibility
