# visualization/renderer.py
import cv2
import numpy as np


class Renderer:

    def __init__(self, scale=6, padding=30):
        self.pitch_length = 105.0
        self.pitch_width = 68.0
        self.scale = scale
        self.padding = padding

        self.canvas_width = int(self.pitch_length * self.scale) + (
            2 * self.padding
        )
        self.canvas_height = int(self.pitch_width * self.scale) + (
            2 * self.padding
        )

    def meter_to_pixel(self, x_meters, y_meters):
        pixel_x = int(self.padding + (x_meters * self.scale))
        pixel_y = int(self.padding + (y_meters * self.scale))
        return pixel_x, pixel_y

    def draw_tactical_pitch_base(self):
        pitch_img = np.zeros(
            (self.canvas_height, self.canvas_width, 3), dtype=np.uint8
        )
        pitch_img[:] = (45, 140, 60)

        white = (255, 255, 255)
        line_thickness = 2

        top_left = self.meter_to_pixel(0, 0)
        bottom_right = self.meter_to_pixel(self.pitch_length, self.pitch_width)
        cv2.rectangle(pitch_img, top_left, bottom_right, white, line_thickness)

        mid_top = self.meter_to_pixel(self.pitch_length / 2, 0)
        mid_bottom = self.meter_to_pixel(self.pitch_length / 2, self.pitch_width)
        cv2.line(pitch_img, mid_top, mid_bottom, white, line_thickness)

        center_spot = self.meter_to_pixel(
            self.pitch_length / 2, self.pitch_width / 2
        )
        cv2.circle(pitch_img, center_spot, 4, white, -1)

        circle_radius_px = int(9.15 * self.scale)
        cv2.circle(
            pitch_img, center_spot, circle_radius_px, white, line_thickness
        )

        l_box_top_l = self.meter_to_pixel(0, 34.0 - 20.16)
        l_box_bot_r = self.meter_to_pixel(16.5, 34.0 + 20.16)
        cv2.rectangle(pitch_img, l_box_top_l, l_box_bot_r, white, line_thickness)

        r_box_top_l = self.meter_to_pixel(
            self.pitch_length - 16.5, 34.0 - 20.16
        )
        r_box_bot_r = self.meter_to_pixel(self.pitch_length, 34.0 + 20.16)
        cv2.rectangle(pitch_img, r_box_top_l, r_box_bot_r, white, line_thickness)

        l_goal_top_l = self.meter_to_pixel(0, 34.0 - 9.16)
        l_goal_bot_r = self.meter_to_pixel(5.5, 34.0 + 9.16)
        cv2.rectangle(
            pitch_img, l_goal_top_l, l_goal_bot_r, white, line_thickness
        )

        r_goal_top_l = self.meter_to_pixel(self.pitch_length - 5.5, 34.0 - 9.16)
        r_goal_bot_r = self.meter_to_pixel(self.pitch_length, 34.0 + 9.16)
        cv2.rectangle(
            pitch_img, r_goal_top_l, r_goal_bot_r, white, line_thickness
        )

        return pitch_img

    def render_tactical_view(self, objects):
        pitch_canvas = self.draw_tactical_pitch_base()

        for obj in objects:
            coords = obj.get("pitch_coords")
            if coords is None:
                continue

            if obj.get("class_name") == "referee":
                continue

            x_m, y_m = coords
            px_x, px_y = self.meter_to_pixel(x_m, y_m)

            if obj["class_name"] == "ball":
                color = (0, 255, 255)
                radius = 4
                cv2.circle(pitch_canvas, (px_x, px_y), radius, color, -1)
            else:
                team_id = obj.get("team")
                if team_id == 0:
                    color = (255, 50, 50)
                elif team_id == 1:
                    color = (50, 50, 255)
                else:
                    color = (200, 200, 200)

                cv2.circle(pitch_canvas, (px_x, px_y), 7, color, -1)
                cv2.circle(pitch_canvas, (px_x, px_y), 7, (0, 0, 0), 1)

                cv2.putText(
                    pitch_canvas,
                    str(obj["id"]),
                    (px_x - 5, px_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 255),
                    1,
                )

        return pitch_canvas

    def add_minimap_overlay(self, frame, tactical_pitch, width_ratio=0.3):
        output_frame = frame.copy()

        target_width = int(frame.shape[1] * width_ratio)
        aspect_ratio = self.canvas_height / self.canvas_width
        target_height = int(target_width * aspect_ratio)

        resized_minimap = cv2.resize(
            tactical_pitch, (target_width, target_height)
        )

        offset_x = frame.shape[1] - target_width - 20
        offset_y = 20

        output_frame[
            offset_y : offset_y + target_height,
            offset_x : offset_x + target_width,
        ] = resized_minimap

        cv2.rectangle(
            output_frame,
            (offset_x, offset_y),
            (offset_x + target_width, offset_y + target_height),
            (200, 200, 200),
            2,
        )

        return output_frame

    def render_summary_dashboard(self, player_stats, possession_counts):
        """Generates a side-by-side comparative team highlight board."""
        canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
        canvas[:] = (35, 35, 35)

        white = (255, 255, 255)
        accent_blue = (255, 100, 50)
        accent_red = (50, 50, 255)
        yellow = (0, 255, 255)
        gray = (150, 150, 150)

        # 1. Header Title
        cv2.rectangle(canvas, (0, 0), (1280, 90), (20, 20, 20), -1)
        cv2.putText(
            canvas,
            "MATCH PERFORMANCE ANALYTICS",
            (340, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            yellow,
            3,
            cv2.LINE_AA,
        )

        # 2. Possession Component
        total_pos = possession_counts.get(0, 0) + possession_counts.get(1, 0)
        pos_0 = (
            (possession_counts.get(0, 0) / total_pos * 100)
            if total_pos > 0
            else 50.0
        )
        pos_1 = (
            (possession_counts.get(1, 0) / total_pos * 100)
            if total_pos > 0
            else 50.0
        )

        cv2.putText(
            canvas,
            "BALL POSSESSION",
            (490, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            white,
            2,
            cv2.LINE_AA,
        )
        bar_x, bar_y, bar_w, bar_h = 340, 160, 600, 30
        split_w = int(bar_w * (pos_0 / 100.0))

        cv2.rectangle(
            canvas, (bar_x, bar_y), (bar_x + split_w, bar_y + bar_h), accent_blue, -1
        )
        cv2.rectangle(
            canvas,
            (bar_x + split_w, bar_y),
            (bar_x + bar_w, bar_y + bar_h),
            accent_red,
            -1,
        )

        cv2.putText(
            canvas,
            f"Team Blue: {pos_0:.1f}%",
            (bar_x - 220, bar_y + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            accent_blue,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Team Red: {pos_1:.1f}%",
            (bar_x + bar_w + 20, bar_y + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            accent_red,
            2,
            cv2.LINE_AA,
        )

        # 3. Filter Players into Teams
        team0_pids = [
            pid
            for pid, data in player_stats.items()
            if pid != -1 and data.get("team") == 0
        ]
        team1_pids = [
            pid
            for pid, data in player_stats.items()
            if pid != -1 and data.get("team") == 1
        ]

        # Core queries per team
        f_t0 = max(
            team0_pids, key=lambda x: player_stats[x]["max_speed"], default=None
        )
        w_t0 = max(
            team0_pids,
            key=lambda x: player_stats[x].get("walk_distance", 0.0),
            default=None,
        )
        d_t0 = max(
            team0_pids, key=lambda x: player_stats[x]["distance"], default=None
        )

        f_t1 = max(
            team1_pids, key=lambda x: player_stats[x]["max_speed"], default=None
        )
        w_t1 = max(
            team1_pids,
            key=lambda x: player_stats[x].get("walk_distance", 0.0),
            default=None,
        )
        d_t1 = max(
            team1_pids, key=lambda x: player_stats[x]["distance"], default=None
        )

        # Rendering layout constraints
        col1_x, col2_x = 100, 700
        start_y = 280
        row_gap = 80

        # --- TEAM BLUE GRAPHIC PANEL ---
        cv2.rectangle(
            canvas, (col1_x - 20, start_y - 40), (col1_x + 500, 630), (45, 45, 45), -1
        )
        cv2.rectangle(
            canvas,
            (col1_x - 20, start_y - 40),
            (col1_x + 500, 630),
            accent_blue,
            2,
        )
        cv2.putText(
            canvas,
            "TEAM BLUE HIGHLIGHTS",
            (col1_x, start_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            yellow,
            2,
            cv2.LINE_AA,
        )

        if f_t0 is not None:
            txt = f"Fastest Sprint: Player #{f_t0} ({player_stats[f_t0]['max_speed']:.1f} km/h)"
            cv2.putText(
                canvas,
                txt,
                (col1_x, start_y + row_gap),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                white,
                2,
                cv2.LINE_AA,
            )
        if w_t0 is not None:
            txt = f"Most Walking: Player #{w_t0} ({player_stats[w_t0].get('walk_distance', 0.0):.1f}m)"
            cv2.putText(
                canvas,
                txt,
                (col1_x, start_y + (row_gap * 2)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                white,
                2,
                cv2.LINE_AA,
            )
        if d_t0 is not None:
            txt = f"Top Distance: Player #{d_t0} ({player_stats[d_t0]['distance']:.1f}m)"
            cv2.putText(
                canvas,
                txt,
                (col1_x, start_y + (row_gap * 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                gray,
                1,
                cv2.LINE_AA,
            )

        # --- TEAM RED GRAPHIC PANEL ---
        cv2.rectangle(
            canvas, (col2_x - 20, start_y - 40), (col2_x + 500, 630), (45, 45, 45), -1
        )
        cv2.rectangle(
            canvas,
            (col2_x - 20, start_y - 40),
            (col2_x + 500, 630),
            accent_red,
            2,
        )
        cv2.putText(
            canvas,
            "TEAM RED HIGHLIGHTS",
            (col2_x, start_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            yellow,
            2,
            cv2.LINE_AA,
        )

        if f_t1 is not None:
            txt = f"Fastest Sprint: Player #{f_t1} ({player_stats[f_t1]['max_speed']:.1f} km/h)"
            cv2.putText(
                canvas,
                txt,
                (col2_x, start_y + row_gap),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                white,
                2,
                cv2.LINE_AA,
            )
        if w_t1 is not None:
            txt = f"Most Walking: Player #{w_t1} ({player_stats[w_t1].get('walk_distance', 0.0):.1f}m)"
            cv2.putText(
                canvas,
                txt,
                (col2_x, start_y + (row_gap * 2)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                white,
                2,
                cv2.LINE_AA,
            )
        if d_t1 is not None:
            txt = f"Top Distance: Player #{d_t1} ({player_stats[d_t1]['distance']:.1f}m)"
            cv2.putText(
                canvas,
                txt,
                (col2_x, start_y + (row_gap * 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                gray,
                1,
                cv2.LINE_AA,
            )

        # Footer branding
        cv2.rectangle(canvas, (0, 680), (1280, 720), (20, 20, 20), -1)
        cv2.putText(
            canvas,
            "Generated via YOLOv8 & Homography Tracking Pipeline",
            (420, 705),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (150, 150, 150),
            1,
            cv2.LINE_AA,
        )

        return canvas