import cv2
import numpy as np
from pathlib import Path
import config

from utils.video_utils import read_video, save_video
from tracking.tracker import Tracker
from team_assignment.team_assigner import TeamAssigner
from transformation.transformer import Transformer
from visualization.render import Renderer
from stat_engine.statistics_engine import StatisticsEngine


def draw_main_frame_annotations(frame, tracks):
    annotated_frame = frame.copy()
    for obj in tracks:
        x1, y1, x2, y2 = map(int, obj["bbox"])
        cls_name = obj["class_name"]
        track_id = obj.get("id", -1)
        team = obj.get("team", -1)

        if cls_name == "ball":
            color = (0, 255, 255)
        elif team == 0:
            color = (255, 50, 50)
        elif team == 1:
            color = (50, 50, 255)
        else:
            color = (240, 240, 240)

        if cls_name in ["player", "goalkeeper"]:
            x_center = int((x1 + x2) / 2)
            y_bottom = int(y2)
            cv2.ellipse(annotated_frame, (x_center, y_bottom),
                        (int((x2 - x1) / 2), int((x2 - x1) * 0.2)),
                        0, 0, 360, color, 2)
            if track_id != -1:
                cv2.putText(annotated_frame, f"ID {track_id}",
                            (x_center - 15, y_bottom + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

        elif cls_name == "referee":
            x_center = int((x1 + x2) / 2)
            y_bottom = int(y2)
            cv2.ellipse(annotated_frame, (x_center, y_bottom),
                        (int((x2 - x1) / 2), int((x2 - x1) * 0.2)),
                        0, 0, 360, (0, 255, 255), 2)
            if track_id != -1:
                cv2.putText(annotated_frame, f"REF {track_id}",
                            (x_center - 15, y_bottom + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)

        elif cls_name == "ball":
            x_center = int((x1 + x2) / 2)
            y_center = int((y1 + y2) / 2)
            cv2.circle(annotated_frame, (x_center, y_center),
                       int((x2 - x1) / 2), color, -1)

    return annotated_frame


def main():
    print("🚀 Starting Football Analytics Pipeline...")

    # ── 1. Load video ──────────────────────────────────────────────────────────
    frames, fps, width, height = read_video(config.INPUT_VIDEO)
    print(f"Loaded {len(frames)} frames at {fps:.1f} fps ({width}x{height})")

    # ── 2. Initialize Core Modules ─────────────────────────────────────────────
    tracker = Tracker(config.YOLO_MODEL_PATH)
    team_assigner = TeamAssigner()
    transformer = Transformer(config.POSE_MODEL_PATH)
    renderer = Renderer(scale=6, padding=30)
    stats_engine = StatisticsEngine()

    # ── 3. Run Inference Tracking & Match Fits ─────────────────────────────────
    tracks = tracker.track_video(frames)
    team_assigner.fit(frames, tracks)

    # ── 4. Homography Warm-up ──────────────────────────────────────────────────
    print("Warming up homography mapping context...")
    warmup_frames = min(int(fps * 5), len(frames))
    homography_ready = False
    for frame in frames[:warmup_frames]:
        kp = transformer.detect_pitch_keypoints(frame)
        if transformer.compute_homography(kp):
            homography_ready = True
            print("✅ Homography translation space validated.")
            break

    if not homography_ready:
        print("⚠️ Warning: No valid spatial layout locked in the first 5 seconds.")

    # ── 5. Main Processing Pipeline ────────────────────────────────────────────
    output_frames = []
    print("Processing visual telemetry arrays...")

    for frame_idx, (frame, frame_tracks) in enumerate(zip(frames, tracks)):
        # Pipeline execution sequence
        team_assigner.assign(frame, frame_tracks)
        keypoints = transformer.detect_pitch_keypoints(frame)
        transformer.compute_homography(keypoints)
        transformer.transform_tracks(frame_tracks)

        # Update statistical metrics via standalone engine
        stats_engine.update(frame_tracks, fps)

        # Multi-layer canvas rendering
        annotated_frame = draw_main_frame_annotations(frame, frame_tracks)
        tactical_map = renderer.render_tactical_view(frame_tracks)
        combined_frame = renderer.add_minimap_overlay(annotated_frame, tactical_map, width_ratio=0.3)
        output_frames.append(combined_frame)

    # ── 6. Generate Analytical Artifacts ───────────────────────────────────────
    print("📊 Compiling tactical match analytics report...")
    try:
        dashboard_img = renderer.render_summary_dashboard(
            stats_engine.player_stats, 
            stats_engine.possession_counts
        )
        dashboard_output_path = Path(config.OUTPUT_VIDEO).parent / "summary_dashboard.png"
        cv2.imwrite(str(dashboard_output_path), dashboard_img)
        print(f"📋 Metrics dashboard successfully generated at: {dashboard_output_path}")
    except Exception as e:
        print(f"⚠️ Dashboard production pipeline halted: {e}")

    # ── 7. Save Transcoded Output ──────────────────────────────────────────────
    print(f"💾 Saving processed tactical video to {config.OUTPUT_VIDEO}...")
    save_video(output_frames, config.OUTPUT_VIDEO, fps)
    print("✅ Complete! System is production-ready for deployment.")


if __name__ == "__main__":
    main()