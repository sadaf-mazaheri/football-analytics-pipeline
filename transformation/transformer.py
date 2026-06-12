import cv2
import numpy as np
from ultralytics import YOLO


class Transformer:
    def __init__(self, model_path, conf_threshold=0.55, alpha=0.4, h_alpha=0.3,
                 max_reproj_error=1.5, teleport_threshold=10.0):

        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.current_homography = None

        self.alpha = alpha
        self.track_history = {}

        self.h_alpha = h_alpha
        self.max_reproj_error = max_reproj_error
        self.teleport_threshold = teleport_threshold

        self.PITCH_METERS_MAPPING = {

            # ── Left touchline (x = 0) ────────────────────────────────────
            0:  (0.0,    0.0),    # Top-left corner
            1:  (0.0,   13.84),   # Penalty area — top-left
            2:  (0.0,   24.84),   # Goal area — top-left
            3:  (0.0,   43.16),   # Goal area — bottom-left
            4:  (0.0,   54.16),   # Penalty area — bottom-left
            5:  (0.0,   68.0),    # Bottom-left corner

            # ── Left penalty area inner corners ───────────────────────────
            6:  (16.5,  13.84),   # Left pen. area — top-right
            9:  (16.5,  54.16),   # Left pen. area — bottom-right

            # ── Left goal area inner corners ──────────────────────────────
            7:  (5.5,   24.84),   # Left goal area — top-right
            8:  (5.5,   43.16),   # Left goal area — bottom-right

            # ── Left penalty spot & arc intersections ─────────────────────
            10: (11.0,  34.0),    # Left penalty spot
            11: (16.5,  24.85),   # Left penalty arc — top
            12: (16.5,  43.15),   # Left penalty arc — bottom

            # ── Centre / halfway line (x = 52.5) ──────────────────────────
            13: (52.5,   0.0),    # Halfway line — top touchline
            14: (52.5,  24.85),   # Centre circle — top tangent
            15: (52.5,  43.15),   # Centre circle — bottom tangent
            16: (52.5,  68.0),    # Halfway line — bottom touchline

            # ── Right penalty spot & arc (mirrors of 10, 11, 12) ──────────
            17: (88.5,  54.16),   # Right pen. area — bottom-left  (↔ 9)
            18: (94.0,  34.0),    # Right penalty spot              (↔ 10)
            19: (88.5,  24.85),   # Right penalty arc — top         (↔ 11)
            20: (88.5,  43.15),   # Right penalty arc — bottom      (↔ 12)

            # ── Right goal/pen area inner corners (mirrors of 8, 7, 6) ───
            21: (99.5,  43.16),   # Right goal area — bottom-right  (↔ 8)
            22: (88.5,  13.84),   # Right pen. area — top-left      (↔ 6)
            23: (99.5,  24.84),   # Right goal area — top-right     (↔ 7)

            # ── Right touchline (x = 105, mirrors of 0–5) ─────────────────
            24: (105.0,  0.0),    # Top-right corner                (↔ 0)
            25: (105.0, 13.84),   # Penalty area — top-right        (↔ 1)
            26: (105.0, 24.84),   # Goal area — top-right           (↔ 2)
            27: (105.0, 43.16),   # Goal area — bottom-right        (↔ 3)
            28: (105.0, 54.16),   # Penalty area — bottom-right     (↔ 4)
            29: (105.0, 68.0),    # Bottom-right corner             (↔ 5)

            # ── Centre circle left/right tangents ─────────────────────────
            30: (43.35, 34.0),    # Centre circle — left tangent    (↔ 31)
            31: (61.65, 34.0),    # Centre circle — right tangent   (↔ 30)
        }

    # ------------------------------------------------------------------
    def detect_pitch_keypoints(self, frame):    
        results = self.model(frame, verbose=False)[0]
        detected_keypoints = {}

        if results.keypoints is not None and len(results.keypoints) > 0:
            kpts_xy   = results.keypoints.xy[0].cpu().numpy()
            kpts_conf = results.keypoints.conf[0].cpu().numpy()

            for idx, (x, y) in enumerate(kpts_xy):
                if (idx < len(kpts_conf)
                        and kpts_conf[idx] >= self.conf_threshold
                        and idx in self.PITCH_METERS_MAPPING):
                    detected_keypoints[idx] = (float(x), float(y))

        return detected_keypoints

    # ------------------------------------------------------------------
    def _reprojection_error(self, src_pts, dst_pts, H):
        """
        Reprojection error measured in DST space (pitch metres).

        Projects src (image pixels) through H to get predicted pitch coords,
        then compares against actual dst (pitch metres).
        Both sides of the comparison are in metres — apples to apples.
        """
        predicted_dst = cv2.perspectiveTransform(src_pts, H)   # → pitch metres
        errors = np.linalg.norm(predicted_dst[:, 0] - dst_pts[:, 0], axis=1)
        return float(np.mean(errors))

    # ------------------------------------------------------------------
    def compute_homography(self, detected_keypoints):
        src_pts, dst_pts = [], []

        for idx, img_coords in detected_keypoints.items():
            if idx in self.PITCH_METERS_MAPPING:
                src_pts.append(img_coords)
                dst_pts.append(self.PITCH_METERS_MAPPING[idx])

        if len(src_pts) >= 4:
            src_arr = np.array(src_pts, dtype=np.float32).reshape(-1, 1, 2)
            dst_arr = np.array(dst_pts, dtype=np.float32).reshape(-1, 1, 2)

            H, _ = cv2.findHomography(src_arr, dst_arr, cv2.RANSAC, 5.0)

            if H is not None:
                reproj_err = self._reprojection_error(src_arr, dst_arr, H)

                if reproj_err <= self.max_reproj_error:
                    if self.current_homography is None:
                        self.current_homography = H
                    else:
                        self.current_homography = (
                            self.h_alpha * H
                            + (1.0 - self.h_alpha) * self.current_homography
                        )

        return self.current_homography is not None

    # ------------------------------------------------------------------
    def transform_point(self, x, y):
        if self.current_homography is None:
            return None

        point = np.array([[[x, y]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(point, self.current_homography)
        tx = float(transformed[0][0][0])
        ty = float(transformed[0][0][1])

        # Clamp to legal pitch boundaries
        tx = max(0.0, min(105.0, tx))
        ty = max(0.0, min(68.0,  ty))
        return tx, ty

    # ------------------------------------------------------------------
    def transform_tracks(self, objects):
        current_ids = set()

        for obj in objects:
            x1, y1, x2, y2 = obj["bbox"]
            track_id = obj.get("id")
            cls_name  = obj.get("class_name")

            if cls_name == "ball":
                anchor_x = (x1 + x2) / 2.0
                anchor_y = (y1 + y2) / 2.0
            else:
                anchor_x = (x1 + x2) / 2.0
                anchor_y = y2

            raw_coords = self.transform_point(anchor_x, anchor_y)

            if raw_coords is None:
                obj["pitch_coords"] = None
                continue

            if track_id != -1 and cls_name != "ball":
                current_ids.add(track_id)
                raw_x, raw_y = raw_coords

                if track_id not in self.track_history:
                    smoothed_x, smoothed_y = raw_x, raw_y
                else:
                    prev_x, prev_y = self.track_history[track_id]
                    distance = np.sqrt((raw_x - prev_x)**2 + (raw_y - prev_y)**2)
                    if distance > self.teleport_threshold:
                        smoothed_x, smoothed_y = raw_x, raw_y
                    else:
                        smoothed_x = self.alpha * raw_x + (1.0 - self.alpha) * prev_x
                        smoothed_y = self.alpha * raw_y + (1.0 - self.alpha) * prev_y

                self.track_history[track_id] = (smoothed_x, smoothed_y)
                obj["pitch_coords"] = (smoothed_x, smoothed_y)
            else:
                obj["pitch_coords"] = raw_coords

        self.track_history = {
            k: v for k, v in self.track_history.items() if k in current_ids
        }
