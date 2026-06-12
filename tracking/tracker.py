from ultralytics import YOLO
import supervision as sv

from config import (
    CONFIDENCE_THRESHOLD,
    PLAYER_CLASS,
    GOALKEEPER_CLASS,
    REFEREE_CLASS,
    BALL_CLASS
)

class Tracker:
    def __init__(self, model_path):
        self.model = YOLO(model_path)

        # --- Tuned for Dense Sports Tracking ---
        self.byte_tracker = sv.ByteTrack(
            track_activation_threshold=0.3, # Start new tracks at 30% confidence
            lost_track_buffer=60,           # Keep ID alive for 2 seconds (60 frames) of occlusion
            minimum_matching_threshold=0.8, # Stricter matching to prevent ID swapping when players mix
            frame_rate=30
        )
        self.class_names = self.model.names

    def process_frame(self, frame):
        results = self.model(frame, conf=0.1)[0]
        detections = sv.Detections.from_ultralytics(results)

        # --- 1. Track Humans ---
        human_mask = (
            (detections.class_id == PLAYER_CLASS) |
            (detections.class_id == GOALKEEPER_CLASS) |
            (detections.class_id == REFEREE_CLASS) 
        )
        human_detections = detections[human_mask]
        
        # ByteTrack needs to hold IDs through overlapping players
        tracked_humans = self.byte_tracker.update_with_detections(human_detections)

        objects = []

        for i in range(len(tracked_humans.xyxy)):
            x1, y1, x2, y2 = tracked_humans.xyxy[i]
            track_id = tracked_humans.tracker_id[i]
            cls_id = tracked_humans.class_id[i]
            confidence = tracked_humans.confidence[i]

            # Filter out the weak tracks fed to ByteTrack before returning them to visualizer
            if confidence < CONFIDENCE_THRESHOLD:
                continue

            objects.append({
                "id": int(track_id),
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "class": int(cls_id),
                "class_name": self.class_names[int(cls_id)]
            })

        # --- 2. Extract Ball Separately ---
        ball_mask = (
            (detections.class_id == BALL_CLASS) & 
            (detections.confidence >= CONFIDENCE_THRESHOLD) 
        )
        ball_detections = detections[ball_mask]

        for i in range(len(ball_detections.xyxy)):
            x1, y1, x2, y2 = ball_detections.xyxy[i]
            cls_id = ball_detections.class_id[i]
            
            objects.append({
                "id": -1, # No track ID for the ball
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "class": int(cls_id),
                "class_name": self.class_names[int(cls_id)]
            })

        return objects

    def track_video(self, frames):
        all_tracks = []
        for frame in frames:
            all_tracks.append(self.process_frame(frame))
        return all_tracks