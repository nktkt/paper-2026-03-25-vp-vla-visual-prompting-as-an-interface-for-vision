"""Tests for training losses."""

import numpy as np
import pytest

from vpvla.losses import (
    action_loss,
    bin_to_coordinate,
    coordinate_to_bin,
    grounding_loss_bbox,
    grounding_loss_crosshair,
    total_loss,
)


class TestCoordinateBinConversion:
    def test_center_coordinate(self) -> None:
        """Center of image should map to middle bin."""
        bin_idx = coordinate_to_bin(112.0, 224, 1000)
        assert bin_idx == 500

    def test_origin(self) -> None:
        bin_idx = coordinate_to_bin(0.0, 224, 1000)
        assert bin_idx == 0

    def test_max_coordinate(self) -> None:
        bin_idx = coordinate_to_bin(223.0, 224, 1000)
        assert bin_idx == 995  # ~223/224 * 1000

    def test_clamp_negative(self) -> None:
        bin_idx = coordinate_to_bin(-10.0, 224, 1000)
        assert bin_idx == 0

    def test_clamp_beyond_max(self) -> None:
        bin_idx = coordinate_to_bin(300.0, 224, 1000)
        assert bin_idx == 999

    def test_roundtrip(self) -> None:
        """Bin -> coordinate -> bin should be approximately identity."""
        for original_bin in [0, 100, 500, 999]:
            coord = bin_to_coordinate(original_bin, 224, 1000)
            recovered_bin = coordinate_to_bin(coord, 224, 1000)
            assert abs(recovered_bin - original_bin) <= 1


class TestGroundingLossCrosshair:
    def test_perfect_prediction(self) -> None:
        """Perfect prediction should yield near-zero loss."""
        target_x, target_y = 112.0, 112.0
        target_bin_x = coordinate_to_bin(target_x, 224, 1000)
        target_bin_y = coordinate_to_bin(target_y, 224, 1000)

        # Create logits with high value at target bins
        logits_x = np.full(1000, -10.0)
        logits_x[target_bin_x] = 10.0
        logits_y = np.full(1000, -10.0)
        logits_y[target_bin_y] = 10.0

        loss = grounding_loss_crosshair(logits_x, logits_y, target_x, target_y, 224, 224)
        assert loss < 0.01, f"Expected near-zero loss, got {loss}"

    def test_wrong_prediction_high_loss(self) -> None:
        """Uniform logits should yield higher loss than perfect prediction."""
        logits_x = np.zeros(1000)
        logits_y = np.zeros(1000)
        loss = grounding_loss_crosshair(logits_x, logits_y, 112.0, 112.0, 224, 224)
        assert loss > 5.0, f"Expected high loss for uniform logits, got {loss}"

    def test_loss_is_positive(self) -> None:
        rng = np.random.default_rng(42)
        logits_x = rng.standard_normal(1000)
        logits_y = rng.standard_normal(1000)
        loss = grounding_loss_crosshair(logits_x, logits_y, 50.0, 50.0, 224, 224)
        assert loss >= 0.0


class TestGroundingLossBbox:
    def test_perfect_bbox_prediction(self) -> None:
        target_coords = (50.0, 50.0, 150.0, 150.0)
        bins = [
            coordinate_to_bin(50.0, 224, 1000),
            coordinate_to_bin(50.0, 224, 1000),
            coordinate_to_bin(150.0, 224, 1000),
            coordinate_to_bin(150.0, 224, 1000),
        ]
        logits_list = []
        for target_bin in bins:
            logits = np.full(1000, -10.0)
            logits[target_bin] = 10.0
            logits_list.append(logits)

        loss = grounding_loss_bbox(logits_list, target_coords, 224, 224)
        assert loss < 0.01

    def test_loss_is_positive(self) -> None:
        rng = np.random.default_rng(42)
        logits_list = [rng.standard_normal(1000) for _ in range(4)]
        loss = grounding_loss_bbox(logits_list, (50.0, 50.0, 150.0, 150.0), 224, 224)
        assert loss >= 0.0


class TestActionLoss:
    def test_zero_loss(self) -> None:
        """Identical predictions should give zero loss."""
        pred = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        target = pred.copy()
        assert action_loss(pred, target) == pytest.approx(0.0)

    def test_known_loss(self) -> None:
        """Known L1 difference."""
        pred = np.array([[1.0, 0.0]])
        target = np.array([[0.0, 1.0]])
        # |1-0| + |0-1| = 2, mean = 1.0
        assert action_loss(pred, target) == pytest.approx(1.0)

    def test_loss_is_positive(self) -> None:
        rng = np.random.default_rng(42)
        pred = rng.standard_normal((16, 7))
        target = rng.standard_normal((16, 7))
        assert action_loss(pred, target) >= 0.0


class TestTotalLoss:
    def test_event_frame(self) -> None:
        """On event frames, grounding loss should be included."""
        result = total_loss(1.0, 2.0, is_event_frame=True, lambda_coeff=0.1)
        # 1.0 + 0.1 * 1.0 * 2.0 = 1.2
        assert result == pytest.approx(1.2)

    def test_non_event_frame(self) -> None:
        """On non-event frames, grounding loss should be zero."""
        result = total_loss(1.0, 2.0, is_event_frame=False, lambda_coeff=0.1)
        # 1.0 + 0.1 * 0.0 * 2.0 = 1.0
        assert result == pytest.approx(1.0)

    def test_lambda_coefficient(self) -> None:
        """Lambda should scale the grounding loss."""
        result_small = total_loss(1.0, 10.0, is_event_frame=True, lambda_coeff=0.01)
        result_large = total_loss(1.0, 10.0, is_event_frame=True, lambda_coeff=1.0)
        assert result_small < result_large

    def test_default_lambda(self) -> None:
        """Default lambda should be 0.1."""
        result = total_loss(0.0, 10.0, is_event_frame=True)
        # 0.0 + 0.1 * 1.0 * 10.0 = 1.0
        assert result == pytest.approx(1.0)
