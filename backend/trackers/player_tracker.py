from ultralytics import YOLO
import supervision as sv
from typing import List, Dict, Any, Optional
import sys
sys.path.append('../')
from utils import read_stub, save_stub


class PlayerTracker:
    """
    PlayerTracker handles player detection and tracking using YOLO and ByteTrack.
    """

    def __init__(self, model_path: str, batch_size: int = 20, conf: float = 0.5):
        self.model = YOLO(model=model_path)
        self.tracker = sv.ByteTrack()
        self.batch_size = batch_size
        self.conf = conf

    def detect_frames(self, frames: List[Any]) -> List[Any]:
        detections = []
        for i in range(0, len(frames), self.batch_size):
            batch = frames[i:i + self.batch_size]
            batch_detections = self.model.predict(batch, conf=self.conf)
            detections.extend(batch_detections)
        return detections

    def get_object_tracks(
        self,
        frames: List[Any],
        read_from_stub: bool = False,
        stub_path: Optional[str] = None
    ) -> List[Dict[int, Dict[str, List[float]]]]:

        # Optional caching
        if read_from_stub and stub_path:
            cached = read_stub(True, stub_path)
            if cached and len(cached) == len(frames):
                return cached

        detections = self.detect_frames(frames)
        tracks: List[Dict[int, Dict[str, List[float]]]] = []

        for detection in detections:
            cls_names = detection.names
            cls_names_inv = {v: k for k, v in cls_names.items()}

            # Convert YOLO → Supervision
            sup_det = sv.Detections.from_ultralytics(detection)

            # Track objects
            tracked = self.tracker.update_with_detections(sup_det)

            frame_tracks: Dict[int, Dict[str, List[float]]] = {}

            # Iterate properly through tracked detections
            for i, track_id in enumerate(tracked.tracker_id):
                cls_id = tracked.class_id[i]
                bbox = tracked.xyxy[i]

                # Only track players
                # (cls_names_inv maps class_name → class_id)
                if cls_id == cls_names_inv.get("Player"):
                    frame_tracks[int(track_id)] = {
                        "bbox": bbox.tolist()
                    }

            tracks.append(frame_tracks)

        # Save cache
        if stub_path:
            save_stub(stub_path, tracks)

        return tracks
