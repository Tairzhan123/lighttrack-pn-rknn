"""System modes shared by calculation and IO components."""
from enum import Enum, auto


class SystemState(Enum):
    INITIALIZATION = auto()
    FLIGHT = auto()
    COORDINATE = auto()
    ENGAGE = COORDINATE  # Compatibility name for the same accompaniment mode.
    AZIMUTH_FLIGHT = auto()
