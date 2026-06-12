import numpy as np
import cv2
from sklearn.cluster import KMeans

class TeamAssigner:
    def __init__(self):
        self.kmeans = KMeans(n_clusters=2, n_init=10)
        self.fitted = False

    def extract_player_color(self, frame, bbox):
        x1, y1, x2, y2 = map(int, bbox)
        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            return None

        # Take upper half (jersey region)
        crop = crop[:crop.shape[0] // 2, :]

        # Flatten the crop to a list of pixels
        pixels = crop.reshape(-1, 3)
        
        # Cluster the crop into 2 colors (Jersey vs Background)
        kmeans = KMeans(n_clusters=2, n_init=1, random_state=42)
        kmeans.fit(pixels)
        labels = kmeans.labels_
        
        # Reconstruct the label map to spatial dimensions
        clustered_img = labels.reshape(crop.shape[0], crop.shape[1])
        
        # Assume the background is located at the corners of the crop
        corners = [
            clustered_img[0, 0], 
            clustered_img[0, -1], 
            clustered_img[-1, 0], 
            clustered_img[-1, -1]
        ]
        
        # The most common corner label is the background (grass)
        bg_cluster = max(set(corners), key=corners.count)
        
        # The other cluster is the actual jersey
        jersey_cluster = 1 - bg_cluster
        jersey_color = kmeans.cluster_centers_[jersey_cluster]

        return jersey_color

    def fit(self, frames, tracks):
        colors = []

        for frame, objects in zip(frames, tracks):
            for obj in objects:
                # Only fit on standard players. Exclude goalkeepers and referees.
                if obj["class_name"] != "player":
                    continue

                color = self.extract_player_color(frame, obj["bbox"])
                if color is not None:
                    colors.append(color)

        colors = np.array(colors)
        
        if len(colors) == 0:
            raise ValueError("No player colors found to train KMeans.")

        print(f"Collected {len(colors)} player colors")
        self.kmeans.fit(colors)
        self.fitted = True

    def assign(self, frame, objects):
        if not self.fitted:
            raise Exception("Call fit() before assign()")

        for obj in objects:
            # Only assign teams to standard players
            if obj["class_name"] != "player":
                continue

            color = self.extract_player_color(frame, obj["bbox"])
            if color is None:
                continue

            team_id = self.kmeans.predict([color])[0]
            obj["team"] = int(team_id)

        return objects