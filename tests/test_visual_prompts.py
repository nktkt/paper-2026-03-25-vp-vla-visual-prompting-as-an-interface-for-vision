"""Tests for visual prompt generation and overlay."""

import numpy as np

from vpvla.types import BoundingBox, Point2D, PromptType, VisualPrompt
from vpvla.visual_prompts import (
    create_blank_prompt_image,
    overlay_prompt_on_observation,
    render_bounding_box,
    render_crosshair,
    render_visual_prompt,
)


class TestRenderCrosshair:
    def test_crosshair_at_center(self) -> None:
        """Crosshair at image center should have red pixels."""
        image = np.zeros((224, 224, 3), dtype=np.uint8)
        center = Point2D(112, 112)
        result = render_crosshair(image, center)
        # Center pixel should be red
        assert result[112, 112, 0] == 255
        assert result[112, 112, 1] == 0
        assert result[112, 112, 2] == 0

    def test_crosshair_does_not_modify_original(self) -> None:
        """Rendering should not modify the original image."""
        image = np.zeros((224, 224, 3), dtype=np.uint8)
        render_crosshair(image, Point2D(100, 100))
        assert np.all(image == 0)

    def test_crosshair_horizontal_arm(self) -> None:
        """Crosshair should have horizontal pixels."""
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        result = render_crosshair(image, Point2D(50, 50), size=10)
        # Pixel to the right of center should be colored
        assert result[50, 55, 0] == 255

    def test_crosshair_vertical_arm(self) -> None:
        """Crosshair should have vertical pixels."""
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        result = render_crosshair(image, Point2D(50, 50), size=10)
        # Pixel below center should be colored
        assert result[55, 50, 0] == 255

    def test_crosshair_near_edge(self) -> None:
        """Crosshair near image edge should clip gracefully."""
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        result = render_crosshair(image, Point2D(5, 5), size=20)
        assert result.shape == (100, 100, 3)
        assert np.any(result > 0)

    def test_custom_color(self) -> None:
        """Should render with custom color."""
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        result = render_crosshair(image, Point2D(50, 50), color=(0, 0, 255))
        assert result[50, 50, 2] == 255
        assert result[50, 50, 0] == 0


class TestRenderBoundingBox:
    def test_bbox_edges(self) -> None:
        """Bounding box should have colored edges."""
        image = np.zeros((224, 224, 3), dtype=np.uint8)
        bbox = BoundingBox(50, 50, 150, 150)
        result = render_bounding_box(image, bbox)
        # Top edge should be green
        assert result[50, 100, 1] == 255
        # Bottom edge
        assert result[149, 100, 1] == 255
        # Left edge
        assert result[100, 50, 1] == 255
        # Right edge
        assert result[100, 149, 1] == 255

    def test_bbox_interior_unchanged(self) -> None:
        """Interior of bounding box should remain black."""
        image = np.zeros((224, 224, 3), dtype=np.uint8)
        bbox = BoundingBox(50, 50, 150, 150)
        result = render_bounding_box(image, bbox, thickness=2)
        # Interior point should be black
        assert np.all(result[100, 100] == 0)

    def test_bbox_does_not_modify_original(self) -> None:
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        render_bounding_box(image, BoundingBox(10, 10, 50, 50))
        assert np.all(image == 0)


class TestCreateBlankImage:
    def test_shape(self) -> None:
        img = create_blank_prompt_image(224, 224)
        assert img.shape == (224, 224, 3)
        assert img.dtype == np.uint8

    def test_is_black(self) -> None:
        img = create_blank_prompt_image(100, 200)
        assert np.all(img == 0)


class TestRenderVisualPrompt:
    def test_crosshair_prompt(self) -> None:
        prompt = VisualPrompt(
            prompt_type=PromptType.CROSSHAIR,
            crosshair=Point2D(112, 112),
        )
        result = render_visual_prompt(prompt, 224, 224)
        assert result.shape == (224, 224, 3)
        assert np.any(result > 0)

    def test_bbox_prompt(self) -> None:
        prompt = VisualPrompt(
            prompt_type=PromptType.BOUNDING_BOX,
            bbox=BoundingBox(50, 50, 150, 150),
        )
        result = render_visual_prompt(prompt, 224, 224)
        assert result.shape == (224, 224, 3)
        assert np.any(result > 0)

    def test_empty_crosshair(self) -> None:
        """Crosshair prompt with no point should produce blank image."""
        prompt = VisualPrompt(prompt_type=PromptType.CROSSHAIR)
        result = render_visual_prompt(prompt, 224, 224)
        assert np.all(result == 0)


class TestOverlayPrompt:
    def test_overlay_preserves_shape(self) -> None:
        obs = np.full((224, 224, 3), 128, dtype=np.uint8)
        prompt = np.zeros((224, 224, 3), dtype=np.uint8)
        prompt[100:110, 100:110] = (255, 0, 0)
        result = overlay_prompt_on_observation(obs, prompt)
        assert result.shape == (224, 224, 3)

    def test_overlay_blank_prompt_unchanged(self) -> None:
        """Overlaying a blank prompt should not change the observation."""
        obs = np.full((100, 100, 3), 128, dtype=np.uint8)
        prompt = np.zeros((100, 100, 3), dtype=np.uint8)
        result = overlay_prompt_on_observation(obs, prompt)
        np.testing.assert_array_equal(result, obs)

    def test_overlay_modifies_prompt_region(self) -> None:
        """Prompt region should be different from original observation."""
        obs = np.full((100, 100, 3), 128, dtype=np.uint8)
        prompt = np.zeros((100, 100, 3), dtype=np.uint8)
        prompt[40:60, 40:60] = (255, 0, 0)
        result = overlay_prompt_on_observation(obs, prompt, alpha=0.7)
        # The prompt region should differ from the original
        assert not np.array_equal(result[50, 50], obs[50, 50])
