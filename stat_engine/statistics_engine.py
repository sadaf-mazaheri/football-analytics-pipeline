import numpy as np

class StatisticsEngine:
    def __init__(self, possession_threshold=2.5, walking_threshold=6.0):
        """
        Manages spatial and motion telemetry data for match tracking analysis.
        
        Args:
            possession_threshold (float): Max distance (meters) to award possession to a player.
            walking_threshold (float): Speed upper bound (km/h) to classify movement as walking.
        """
        self.player_stats = {}
        self.possession_counts = {0: 0, 1: 0}
        self.possession_threshold = possession_threshold
        self.walking_threshold = walking_threshold

    def update(self, frame_tracks, fps):
        """
        Updates cumulative tracking statistics using current frame metadata.
        """
        ball_coords = None
        closest_player_obj = None
        min_ball_distance = float('inf')

        # Pass 1: Extract ball location for proximity checks
        for obj in frame_tracks:
            if obj["class_name"] == "ball":
                ball_coords = obj.get("pitch_coords")
                break

        # Pass 2: Calculate telemetry metrics across active player positions
        for obj in frame_tracks:
            cls_name = obj["class_name"]
            if cls_name in ["player", "goalkeeper"]:
                pid = obj.get("id", -1)
                team = obj.get("team")
                coords = obj.get("pitch_coords")
                
                if pid == -1 or coords is None:
                    continue
                
                # Register new tracked players dynamically
                if pid not in self.player_stats:
                    self.player_stats[pid] = {
                        "team": team,
                        "distance": 0.0,
                        "max_speed": 0.0,
                        "walk_distance": 0.0,
                        "last_coords": None
                    }
                
                if team is not None:
                    self.player_stats[pid]["team"] = team

                # Compute motion deltas relative to previous frame position
                last_coords = self.player_stats[pid]["last_coords"]
                if last_coords is not None:
                    distance_delta = np.sqrt((coords[0] - last_coords[0])**2 + (coords[1] - last_coords[1])**2)
                    
                    # Accumulate total covering distance
                    self.player_stats[pid]["distance"] += distance_delta
                    
                    # Convert meters/frame to absolute km/h
                    current_speed = distance_delta * fps * 3.6
                    
                    if current_speed > self.player_stats[pid]["max_speed"]:
                        self.player_stats[pid]["max_speed"] = current_speed
                    
                    # Aggregate low-intensity walking logs
                    if current_speed < self.walking_threshold:
                        self.player_stats[pid]["walk_distance"] += distance_delta
                
                self.player_stats[pid]["last_coords"] = coords

                # Measure structural spatial proximity to the ball
                if ball_coords is not None:
                    ball_dist = np.sqrt((coords[0] - ball_coords[0])**2 + (coords[1] - ball_coords[1])**2)
                    if ball_dist < min_ball_distance:
                        min_ball_distance = ball_dist
                        closest_player_obj = obj

        # Log tactical team possession if a player is within bounds
        if closest_player_obj is not None and min_ball_distance < self.possession_threshold:
            ball_holder_team = closest_player_obj.get("team")
            if ball_holder_team in [0, 1]:
                self.possession_counts[ball_holder_team] += 1