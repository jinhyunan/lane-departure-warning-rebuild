"""Causal near-marking alert for consecutive VIL-style samples at 10 Hz."""

from dataclasses import dataclass
from math import isfinite

ANCHOR = 10  # HEIGHTS[10] = 0.86
REFERENCE_DISTANCE = 0.12


@dataclass(frozen=True)
class Policy:
    confidence: float = 0.5
    enter: float = REFERENCE_DISTANCE
    confirm: int = 1
    release_margin: float = 0.0


class ProximityWarning:
    """Create one instance per clip. Unknown evidence interrupts confirmation."""

    def __init__(self, policy: Policy):
        self.policy = policy
        self.streak = 0
        self.active = False

    def update(self, observations):
        """Each side provides (normalized x, confidence). Return bool or unknown (None)."""
        distances = [
            abs(x - 0.5)
            for x, score in observations
            if isfinite(x) and 0 <= x <= 1 and score >= self.policy.confidence
        ]
        limit = self.policy.enter + (self.policy.release_margin if self.active else 0)
        near = any(d <= limit for d in distances)
        if near:
            self.streak += 1
            self.active = self.streak >= self.policy.confirm
            return self.active
        self.streak = 0
        self.active = False
        return False if len(distances) == 2 else None


def observations(decoded):
    return [(float(decoded[i]), float(decoded[26 + i])) for i in (ANCHOR, 13 + ANCHOR)]
