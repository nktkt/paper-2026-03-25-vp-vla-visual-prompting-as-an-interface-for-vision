# VP-VLA: Visual Prompting as an Interface for Vision-Language-Action Models

An unofficial implementation of the VP-VLA framework from the paper
"VP-VLA: Visual Prompting as an Interface for Vision-Language-Action Models"
([arXiv: 2603.22003](https://arxiv.org/abs/2603.22003)).

## What This Project Implements

VP-VLA is a dual-system framework for robotic manipulation that decouples high-level reasoning from low-level control via structured visual prompts. This project implements:

- **Visual Prompt Generation**: Crosshair markers (interaction anchors for target objects) and bounding boxes (spatial constraints for placement regions) rendered onto observation images
- **Event-Driven Task Decomposition** (Eq. 2): Gripper state change detection that triggers re-planning only at semantic phase transitions
- **System 2 Planner** (Eqs. 3-4): Abstract interface + simulated implementation for task decomposition and visual prompt generation
- **System 1 Controller** (Eqs. 5-6): Abstract interface + simulated implementation for VLA policy conditioned on visual prompts
- **Training Losses** (Eq. 7): Grounding loss (cross-entropy over N=1000 spatial bins), action loss (L1), and combined loss with event-conditioned weighting
- **Full Pipeline Orchestration**: End-to-end dual-system pipeline with event-driven planner invocation

## Relation to the Original Paper

This is a **structural and algorithmic reimplementation**. It reproduces the pipeline architecture, loss functions, and event-driven decomposition logic. It uses simulated models (rule-based planner, synthetic controller) rather than actual VLMs (Qwen3-VL-4B) or segmentation models (SAM3), so it does not reproduce the benchmark results.

## What Is Included / Intentionally Omitted

**Included:**
- All core algorithms (visual prompts, event detection, losses, pipeline)
- Abstract interfaces for both System 2 Planner and System 1 Controller
- Simulated implementations for testing
- 54 unit tests
- Demo script

**Intentionally omitted:**
- Actual VLM inference (Qwen3-VL-4B)
- SAM3 segmentation
- Robot dataset training (RoboCasa, SimplerEnv, BridgeDataV2)
- Real robot execution
- starVLA / OpenVLA-OFT codebase integration

## Project Structure

```
vpvla/
  __init__.py              # Package exports
  types.py                 # Data classes (Observation, Action, VisualPrompt, etc.)
  visual_prompts.py        # Crosshair/bounding box rendering and overlay
  event_detector.py        # Event-driven transition detection (Eq. 2)
  planner.py               # System 2 Planner (abstract + simulated)
  controller.py            # System 1 Controller (abstract + simulated)
  losses.py                # Grounding loss + action loss + combined loss (Eq. 7)
  pipeline.py              # Full VP-VLA pipeline orchestration
tests/
  test_visual_prompts.py   # Visual prompt rendering tests
  test_event_detector.py   # Event detection tests
  test_losses.py           # Loss computation tests
  test_pipeline.py         # Pipeline orchestration tests
examples/
  demo.py                  # End-to-end demonstration
docs/
  plan.md                  # Implementation plan
  assumptions.md           # Assumptions and limitations
  review.md                # Post-implementation review
```

## Requirements

- Python >= 3.10
- NumPy >= 1.24.0

Dev dependencies: pytest, ruff, mypy

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Usage

### Basic Pipeline

```python
from vpvla import (
    BoundingBox, GripperState, Observation, Point2D,
    SimulatedPlanner, SimulatedController, VPVLAPipeline,
)
import numpy as np

# Define known object/location positions
planner = SimulatedPlanner(
    object_locations={"bottle": Point2D(100, 80)},
    location_boxes={"cabinet": BoundingBox(140, 100, 200, 180)},
)
controller = SimulatedController(action_dim=7, chunk_size=16)
pipeline = VPVLAPipeline(planner, controller)

# Initialize with instruction
pipeline.reset("pick up the bottle, place it in the cabinet")

# Step through the episode
obs = Observation(
    images=[np.full((224, 224, 3), 128, dtype=np.uint8)],
    gripper_state=GripperState.OPEN,
)
result = pipeline.step(obs)
print(f"Subtask: {result.current_subtask.description}")
print(f"Actions: {result.action_chunk.chunk_size} steps")
```

### Visual Prompt Rendering

```python
from vpvla import render_crosshair, render_bounding_box, Point2D, BoundingBox
import numpy as np

image = np.full((224, 224, 3), 128, dtype=np.uint8)
# Crosshair for target object
image_with_crosshair = render_crosshair(image, Point2D(100, 80))
# Bounding box for placement region
image_with_bbox = render_bounding_box(image, BoundingBox(60, 60, 180, 160))
```

### Loss Computation

```python
from vpvla import grounding_loss_crosshair, action_loss, total_loss
import numpy as np

# Grounding loss (cross-entropy over 1000 bins)
logits_x = np.random.randn(1000)
logits_y = np.random.randn(1000)
l_ground = grounding_loss_crosshair(logits_x, logits_y, 100.0, 80.0, 224, 224)

# Action loss (L1)
l_action = action_loss(np.random.randn(16, 7), np.random.randn(16, 7))

# Combined loss (Eq. 7)
l_total = total_loss(l_action, l_ground, is_event_frame=True, lambda_coeff=0.1)
```

## Example

Run the full demonstration:

```bash
python examples/demo.py
```

This shows: visual prompt generation, event-driven decomposition, full pipeline execution, and training loss computation.

## Testing

```bash
pytest tests/ -v
```

All 54 tests should pass, covering:
- Crosshair and bounding box rendering (edge cases, clipping, colors)
- Event detection (transitions, reset, step counting)
- Grounding loss (perfect/random predictions, bin conversion roundtrip)
- Action loss (L1 computation)
- Combined loss with lambda weighting
- Pipeline orchestration (planner invocation, subtask advancement)

## Limitations

- Uses simulated models; real VP-VLA requires Qwen3-VL-4B + SAM3
- Task decomposition is rule-based, not VLM-powered
- No training loop (only loss functions)
- Cannot reproduce benchmark results without real models and datasets
- Single-camera support tested (paper uses overhead + wrist cameras)

## Future Work

- Integration with real VLMs (Qwen3-VL) for System 2 Planner
- SAM3 integration for spatial grounding
- Training loop with real robot demonstration data
- Multi-camera observation support
- Action decoder implementations (MLP, diffusion-based)

## Disclaimer

This is an **unofficial implementation** created for educational and research purposes.
It is not affiliated with the original authors. See the original paper for authoritative details:
[arXiv: 2603.22003](https://arxiv.org/abs/2603.22003).
