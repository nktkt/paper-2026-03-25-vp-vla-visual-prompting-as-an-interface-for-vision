"""Training losses for VP-VLA (Section 3.3, Eq. 7).

Implements:
- Grounding loss: Cross-entropy over N=1000 discretized spatial bins
- Action loss: L1 loss for action prediction
- Combined loss: L_total = L_action(theta) + lambda * 1_event * L_grounding(omega)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

# Default number of spatial bins (matching Qwen-3-VL spatial tokenization)
DEFAULT_NUM_BINS = 1000


def coordinate_to_bin(
    coord: float,
    image_size: int,
    num_bins: int = DEFAULT_NUM_BINS,
) -> int:
    """Convert a continuous image coordinate to a discretized bin index.

    The paper divides image dimensions into N=1000 uniform bins.

    Args:
        coord: Coordinate value in pixel space [0, image_size).
        image_size: Size of the image dimension (height or width).
        num_bins: Number of discretization bins.

    Returns:
        Bin index in [0, num_bins).
    """
    normalized = coord / image_size
    bin_idx = int(normalized * num_bins)
    return max(0, min(num_bins - 1, bin_idx))


def bin_to_coordinate(
    bin_idx: int,
    image_size: int,
    num_bins: int = DEFAULT_NUM_BINS,
) -> float:
    """Convert a bin index back to a continuous image coordinate.

    Args:
        bin_idx: Bin index in [0, num_bins).
        image_size: Size of the image dimension.
        num_bins: Number of discretization bins.

    Returns:
        Coordinate value in pixel space.
    """
    return (bin_idx + 0.5) / num_bins * image_size


def grounding_loss_crosshair(
    predicted_logits_x: npt.NDArray[np.floating[Any]],
    predicted_logits_y: npt.NDArray[np.floating[Any]],
    target_x: float,
    target_y: float,
    image_width: int,
    image_height: int,
    num_bins: int = DEFAULT_NUM_BINS,
) -> float:
    """Compute grounding loss for a crosshair (target object center).

    Cross-entropy loss over discretized spatial bins for the 2D location.

    Args:
        predicted_logits_x: Predicted logits for x-coordinate, shape (num_bins,).
        predicted_logits_y: Predicted logits for y-coordinate, shape (num_bins,).
        target_x: Ground truth x-coordinate in pixels.
        target_y: Ground truth y-coordinate in pixels.
        image_width: Image width for normalization.
        image_height: Image height for normalization.
        num_bins: Number of spatial bins.

    Returns:
        Cross-entropy grounding loss (scalar).
    """
    target_bin_x = coordinate_to_bin(target_x, image_width, num_bins)
    target_bin_y = coordinate_to_bin(target_y, image_height, num_bins)

    loss_x = _cross_entropy_loss(predicted_logits_x, target_bin_x)
    loss_y = _cross_entropy_loss(predicted_logits_y, target_bin_y)

    return (loss_x + loss_y) / 2.0


def grounding_loss_bbox(
    predicted_logits: list[npt.NDArray[np.floating[Any]]],
    target_coords: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
    num_bins: int = DEFAULT_NUM_BINS,
) -> float:
    """Compute grounding loss for a bounding box [x1, y1, x2, y2].

    Cross-entropy loss over discretized bins for all 4 coordinates.

    Args:
        predicted_logits: List of 4 logit arrays, one per coordinate.
        target_coords: Ground truth (x1, y1, x2, y2) in pixels.
        image_width: Image width.
        image_height: Image height.
        num_bins: Number of spatial bins.

    Returns:
        Average cross-entropy loss across all 4 coordinates.
    """
    sizes = [image_width, image_height, image_width, image_height]
    total_loss = 0.0

    for logits, coord, size in zip(predicted_logits, target_coords, sizes):
        target_bin = coordinate_to_bin(coord, size, num_bins)
        total_loss += _cross_entropy_loss(logits, target_bin)

    return total_loss / 4.0


def action_loss(
    predicted_actions: npt.NDArray[np.floating[Any]],
    target_actions: npt.NDArray[np.floating[Any]],
) -> float:
    """Compute L1 action loss.

    Args:
        predicted_actions: Predicted action chunk, shape (chunk_size, action_dim).
        target_actions: Ground truth actions, shape (chunk_size, action_dim).

    Returns:
        Mean L1 loss (scalar).
    """
    return float(np.mean(np.abs(predicted_actions - target_actions)))


def total_loss(
    l_action: float,
    l_grounding: float,
    is_event_frame: bool,
    lambda_coeff: float = 0.1,
) -> float:
    """Compute the total VP-VLA training loss (Eq. 7).

    L_total = L_action(theta) + lambda * 1_event * L_grounding(omega)

    The grounding loss is only applied at key frames (first frame and
    frames where an event transition E_t = 1 is detected).

    Args:
        l_action: Action prediction loss.
        l_grounding: Grounding prediction loss.
        is_event_frame: Whether this is a key frame where grounding applies.
        lambda_coeff: Coefficient lambda (default 0.1 as in paper).

    Returns:
        Total loss (scalar).
    """
    indicator = 1.0 if is_event_frame else 0.0
    return l_action + lambda_coeff * indicator * l_grounding


def _cross_entropy_loss(
    logits: npt.NDArray[np.floating[Any]],
    target_idx: int,
) -> float:
    """Compute cross-entropy loss for a single classification target.

    Uses log-sum-exp trick for numerical stability.

    Args:
        logits: Predicted logits, shape (num_classes,).
        target_idx: Ground truth class index.

    Returns:
        Cross-entropy loss (scalar).
    """
    logits = np.asarray(logits, dtype=np.float64)
    max_logit = np.max(logits)
    log_sum_exp = max_logit + np.log(np.sum(np.exp(logits - max_logit)))
    return float(log_sum_exp - logits[target_idx])
