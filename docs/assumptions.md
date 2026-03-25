# Assumptions and Limitations

## Environment Constraints

1. **No GPU available**: This implementation runs on CPU only. The paper uses 8 GPUs for training.
2. **No model weights**: We do not have Qwen3-VL-4B-Instruct or SAM3 model checkpoints.
3. **No robot datasets**: RoboCasa, SimplerEnv, BridgeDataV2, OXE datasets are not available.
4. **No robot hardware**: No Franka Research 3 or other robot arms.

## Implementation Assumptions

1. **Image representation**: Observations are represented as numpy arrays (H, W, 3) in uint8 RGB format. Default resolution is 224x224 as in the paper.
2. **Visual prompt rendering**: We use basic numpy/PIL-like drawing operations. The paper's exact rendering style (crosshair thickness, color, bbox style) is approximated.
3. **Simulated VLM planner**: Task decomposition is simulated with rule-based logic rather than actual Qwen3-VL inference.
4. **Simulated segmentation**: Object/location masks are simulated as bounding boxes at known coordinates rather than SAM3 output.
5. **Action space**: Actions are represented as 7-DoF vectors (6 DOF + gripper) following standard robot manipulation conventions.
6. **Grounding discretization**: N=1000 bins per image dimension, matching the paper's use of Qwen-3-VL's spatial tokenization.

## Key Paper Parameters Reproduced

- λ = 0.1 (grounding loss coefficient)
- N = 1000 (spatial discretization bins)
- Action chunk size concept (sequence of actions)
- Event detection via gripper state change (Eq. 2)
- Crosshair for target objects, bounding box for target locations
- Separate visual prompt image (not direct overlay on RGB)

## What This Implementation Demonstrates

- Visual prompt generation and overlay (crosshairs + bounding boxes)
- Event-driven task decomposition logic (Eq. 2)
- System 2 Planner interface and workflow
- System 1 Controller policy interface
- Grounding loss computation via cross-entropy on discretized spatial bins
- Action loss via L1
- Combined loss (Eq. 7)
- Full pipeline orchestration

## What This Implementation Does NOT Demonstrate

- Actual manipulation task success rates
- Real VLM reasoning for task decomposition
- Real segmentation for visual prompt generation
- Training convergence on real datasets
- Real-world robot execution
- OOD generalization

## Unverified Claims

- The paper claims +5% improvement on RoboCasa and +8.3% on SimplerEnv
- The paper claims visual prompts reduce overfitting and improve OOD generalization
- The paper claims grounding loss is essential (ablation shows 53.8% → 49.4% without it)
- These claims require actual model training and evaluation to verify
