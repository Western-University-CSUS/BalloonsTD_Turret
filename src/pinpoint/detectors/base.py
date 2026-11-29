from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Box:
    """Axis-aligned bounding box in pixels, origin at the top-left corner."""

    x: float
    y: float
    width: float
    height: float

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.width / 2, self.y + self.height / 2

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass(frozen=True)
class Detection:
    box: Box
    score: float               # 0..1; reject anything outside in __post_init__
    colour: str | None = None  # colour class name, None if the detector can't tell

    def __post_init__(self) -> None:
        if not 0 <= self.score <= 1:
            raise ValueError(f"Score must be inside [0,1], got: {self.score}")


class Detector(Protocol):
    """Finds balloons in a BGR frame and returns their boxes"""
    
    def detect(self, frame: np.ndarray) -> list[Detection]: ...
            
        
