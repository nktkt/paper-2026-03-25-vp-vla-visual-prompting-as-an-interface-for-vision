"""Tests for event-driven transition detection."""

from vpvla.event_detector import EventDetector
from vpvla.types import GripperState


class TestEventDetector:
    def test_first_step_triggers(self) -> None:
        """First step should trigger an event when configured."""
        detector = EventDetector(trigger_on_first_step=True)
        assert detector.detect(GripperState.OPEN) is True

    def test_first_step_no_trigger(self) -> None:
        """First step should not trigger when disabled."""
        detector = EventDetector(trigger_on_first_step=False)
        assert detector.detect(GripperState.OPEN) is False

    def test_no_change_no_event(self) -> None:
        """Same gripper state should not trigger an event."""
        detector = EventDetector(trigger_on_first_step=True)
        detector.detect(GripperState.OPEN)
        assert detector.detect(GripperState.OPEN) is False
        assert detector.detect(GripperState.OPEN) is False

    def test_open_to_closed_triggers(self) -> None:
        """Gripper closing should trigger an event."""
        detector = EventDetector(trigger_on_first_step=False)
        detector.detect(GripperState.OPEN)
        assert detector.detect(GripperState.CLOSED) is True

    def test_closed_to_open_triggers(self) -> None:
        """Gripper opening should trigger an event."""
        detector = EventDetector(trigger_on_first_step=False)
        detector.detect(GripperState.CLOSED)
        assert detector.detect(GripperState.OPEN) is True

    def test_multiple_transitions(self) -> None:
        """Should detect multiple consecutive transitions."""
        detector = EventDetector(trigger_on_first_step=False)
        detector.detect(GripperState.OPEN)
        assert detector.detect(GripperState.CLOSED) is True
        assert detector.detect(GripperState.CLOSED) is False
        assert detector.detect(GripperState.OPEN) is True
        assert detector.detect(GripperState.OPEN) is False

    def test_reset(self) -> None:
        """Reset should clear state."""
        detector = EventDetector(trigger_on_first_step=True)
        detector.detect(GripperState.OPEN)
        detector.detect(GripperState.CLOSED)
        detector.reset()
        assert detector.step_count == 0
        # After reset, first step should trigger again
        assert detector.detect(GripperState.OPEN) is True

    def test_step_count(self) -> None:
        detector = EventDetector()
        assert detector.step_count == 0
        detector.detect(GripperState.OPEN)
        assert detector.step_count == 1
        detector.detect(GripperState.OPEN)
        assert detector.step_count == 2
