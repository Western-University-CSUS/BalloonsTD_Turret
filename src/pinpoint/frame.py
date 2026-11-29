from dataclasses import dataclass

from pinpoint.detectors.base import Detection


@dataclass(frozen=True)
class FrameResult:
    """Everything the pipeline produced for one camera frame"""

    frame_id: int
    t_capture: float  # time.monotonic() seconds, taken right after the read
    detections: list[Detection]
    pose: tuple[float, float] | None = None  # gimbal (pan, tilt) deg; None until hardware exists
