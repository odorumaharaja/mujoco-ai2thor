"""Event representation matching AI2-THOR's Event API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np


class Event:
    """Result returned by Controller.step() and Controller.reset()."""

    def __init__(
        self,
        metadata: Dict[str, Any],
        frame: Optional[np.ndarray] = None,
        depth_frame: Optional[np.ndarray] = None,
        instance_segmentation_frame: Optional[np.ndarray] = None,
        instance_masks: Optional[Dict[str, np.ndarray]] = None,
        instance_detections2D: Optional[Dict[str, np.ndarray]] = None,
        third_party_camera_frames: Optional[List[np.ndarray]] = None,
        events: Optional[List["Event"]] = None,
    ) -> None:
        self.metadata: Dict[str, Any] = metadata
        self.frame: Optional[np.ndarray] = frame
        self.depth_frame: Optional[np.ndarray] = depth_frame
        self.instance_segmentation_frame: Optional[np.ndarray] = instance_segmentation_frame
        self.instance_masks: Dict[str, np.ndarray] = instance_masks or {}
        self.instance_detections2D: Dict[str, np.ndarray] = instance_detections2D or {}
        self.third_party_camera_frames: List[np.ndarray] = third_party_camera_frames or []
        self.events: List[Event] = events if events is not None else [self]

    @property
    def cv2img(self) -> Optional[np.ndarray]:
        """BGR image compatible with OpenCV (mirrors AI2-THOR's Event.cv2img)."""
        if self.frame is None:
            return None
        return self.frame[:, :, ::-1].copy()

    def get_object(self, object_id: str) -> Optional[Dict[str, Any]]:
        """Return metadata dict for a given objectId, or None."""
        for obj in self.metadata.get("objects", []):
            if obj.get("objectId") == object_id:
                return obj
        return None

    def objects_by_type(self, object_type: str) -> List[Dict[str, Any]]:
        """Return all object metadata dicts matching objectType."""
        return [
            obj
            for obj in self.metadata.get("objects", [])
            if obj.get("objectType") == object_type
        ]

    def __repr__(self) -> str:
        last_action = self.metadata.get("lastAction")
        success = self.metadata.get("lastActionSuccess")
        shape: Optional[Tuple[int, ...]] = self.frame.shape if self.frame is not None else None
        return f"<Event lastAction={last_action!r} success={success} frame_shape={shape}>"
