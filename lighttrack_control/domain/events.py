from dataclasses import dataclass, field
from typing import Any

@dataclass
class Event:
    timestamp: float
    data: Any
    metadata: dict = field(default_factory=dict)

@dataclass(frozen=True)
class TrackingStopPayload:
    preserve_flight_mode: bool = False

@dataclass
class TrackedFramePayload:
    timestamp: float
    frame: Any
    roi: Any # The [x, y, w, h]

@dataclass
class Track2ControlPayload:
    timestamp: float
    frame: Any
    state: Any # The [x, y, w, h]
    metadata: dict = field(default_factory=dict)
