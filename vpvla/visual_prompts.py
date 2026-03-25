"""Visual prompt generation and overlay (Section 3.2).

Renders crosshairs (interaction anchors) and bounding boxes (spatial constraints)
onto observation images to create visual prompt images I_vp.
"""

from __future__ import annotations

import numpy as np

from vpvla.types import BoundingBox, Image, Point2D, PromptType, VisualPrompt

# NOTE: We use Image (NDArray[uint8]) as return type. Mypy sometimes flags
# numpy array operations as returning Any. The casts below are for type safety.

# Default rendering colors (BGR -> RGB)
CROSSHAIR_COLOR = (255, 0, 0)  # Red crosshair
BBOX_COLOR = (0, 255, 0)  # Green bounding box
CROSSHAIR_SIZE = 15  # Half-length of crosshair arms in pixels
CROSSHAIR_THICKNESS = 2
BBOX_THICKNESS = 2


def render_crosshair(
    image: Image,
    center: Point2D,
    color: tuple[int, int, int] = CROSSHAIR_COLOR,
    size: int = CROSSHAIR_SIZE,
    thickness: int = CROSSHAIR_THICKNESS,
) -> Image:
    """Render a crosshair marker at the specified center point.

    The crosshair serves as an interaction anchor (C in R^2) for target objects
    during 'pick' primitives.

    Args:
        image: Base image to draw on (will be copied).
        center: Center point of the crosshair.
        color: RGB color tuple.
        size: Half-length of crosshair arms.
        thickness: Line thickness in pixels.

    Returns:
        New image with crosshair rendered.
    """
    result = image.copy()
    h, w = result.shape[:2]
    cx, cy = center.x, center.y
    half_t = thickness // 2

    # Horizontal line
    y_start = max(0, cy - half_t)
    y_end = min(h, cy + half_t + 1)
    x_start = max(0, cx - size)
    x_end = min(w, cx + size + 1)
    result[y_start:y_end, x_start:x_end] = color

    # Vertical line
    y_start = max(0, cy - size)
    y_end = min(h, cy + size + 1)
    x_start = max(0, cx - half_t)
    x_end = min(w, cx + half_t + 1)
    result[y_start:y_end, x_start:x_end] = color

    return result  # type: ignore[no-any-return]


def render_bounding_box(
    image: Image,
    bbox: BoundingBox,
    color: tuple[int, int, int] = BBOX_COLOR,
    thickness: int = BBOX_THICKNESS,
) -> Image:
    """Render a bounding box on the image.

    The bounding box serves as a spatial constraint (B in R^4) for target
    placement regions during 'place' primitives.

    Args:
        image: Base image to draw on (will be copied).
        bbox: Bounding box coordinates.
        color: RGB color tuple.
        thickness: Line thickness in pixels.

    Returns:
        New image with bounding box rendered.
    """
    result = image.copy()
    h, w = result.shape[:2]

    x1 = max(0, bbox.x1)
    y1 = max(0, bbox.y1)
    x2 = min(w, bbox.x2)
    y2 = min(h, bbox.y2)

    # Top edge
    result[y1 : min(y1 + thickness, y2), x1:x2] = color
    # Bottom edge
    result[max(y2 - thickness, y1) : y2, x1:x2] = color
    # Left edge
    result[y1:y2, x1 : min(x1 + thickness, x2)] = color
    # Right edge
    result[y1:y2, max(x2 - thickness, x1) : x2] = color

    return result  # type: ignore[no-any-return]


def create_blank_prompt_image(height: int, width: int) -> Image:
    """Create a blank (black) image for visual prompt rendering.

    The paper uses a separate prompt image rather than direct overlay
    on the primary RGB observation.

    Args:
        height: Image height.
        width: Image width.

    Returns:
        Black image of shape (height, width, 3).
    """
    return np.zeros((height, width, 3), dtype=np.uint8)


def render_visual_prompt(
    prompt: VisualPrompt,
    height: int = 224,
    width: int = 224,
) -> Image:
    """Render a visual prompt onto a blank image.

    Args:
        prompt: The visual prompt to render.
        height: Image height.
        width: Image width.

    Returns:
        Image with the visual prompt rendered.
    """
    image = create_blank_prompt_image(height, width)

    if prompt.prompt_type == PromptType.CROSSHAIR and prompt.crosshair is not None:
        image = render_crosshair(image, prompt.crosshair)
    elif prompt.prompt_type == PromptType.BOUNDING_BOX and prompt.bbox is not None:
        image = render_bounding_box(image, prompt.bbox)

    return image


def overlay_prompt_on_observation(
    observation: Image,
    prompt_image: Image,
    alpha: float = 0.7,
) -> Image:
    """Overlay a visual prompt image on top of an observation.

    Uses alpha blending to combine the prompt with the observation.
    Non-black pixels in the prompt are blended with the observation.

    Args:
        observation: The base observation image.
        prompt_image: The visual prompt image (black background).
        alpha: Blending factor for prompt pixels.

    Returns:
        Blended image.
    """
    mask = np.any(prompt_image > 0, axis=-1, keepdims=True).astype(np.float32)
    obs_f = observation.astype(np.float32)
    prompt_f = prompt_image.astype(np.float32)
    blended = obs_f * (1.0 - mask * alpha) + prompt_f * mask * alpha
    return blended.clip(0, 255).astype(np.uint8)  # type: ignore[no-any-return]
