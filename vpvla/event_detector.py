"""Event-driven transition detection (Section 3.2, Eq. 2).

Detects semantic phase transitions in manipulation tasks by monitoring
the robot's gripper state. A change in gripper state (open <-> closed)
serves as a physical proxy for a semantic phase shift.

    E_t = 1(|phi(S_t) - phi(S_{t-1})| > epsilon)

where phi is the gripper state mapping function.
"""

from __future__ import annotations

from vpvla.types import GripperState


class EventDetector:
    """Detects event transitions based on gripper state changes.

    In the paper, the System 2 Planner is invoked only when a transition
    event is detected, reducing computational overhead.
    """

    def __init__(self, trigger_on_first_step: bool = True) -> None:
        """Initialize the event detector.

        Args:
            trigger_on_first_step: Whether to trigger an event on the very first step.
        """
        self._previous_state: GripperState | None = None
        self._trigger_on_first_step = trigger_on_first_step
        self._step_count = 0

    def detect(self, current_state: GripperState) -> bool:
        """Check if a transition event has occurred.

        Args:
            current_state: Current gripper state.

        Returns:
            True if a transition event is detected.
        """
        self._step_count += 1

        # First step: trigger if configured
        if self._previous_state is None:
            self._previous_state = current_state
            return self._trigger_on_first_step

        # Detect state change: |phi(S_t) - phi(S_{t-1})| > 0
        event = current_state != self._previous_state
        self._previous_state = current_state
        return event

    def reset(self) -> None:
        """Reset the detector state for a new episode."""
        self._previous_state = None
        self._step_count = 0

    @property
    def step_count(self) -> int:
        return self._step_count
