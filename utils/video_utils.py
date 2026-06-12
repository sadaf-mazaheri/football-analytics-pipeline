import cv2 
from pathlib import Path


def read_video(video_path):
    """
    Reads a video from disk and returns frames + metadata.

    Args:
        video_path (str or Path)

    Returns:
        frames (list): list of frames (numpy arrays)
        fps (float)
        width (int)
        height (int)
    """
    video_path = Path(video_path)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found {video_path}")
    
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames = []

    while True:

        ret , frame = cap.read()
        if not ret:
            break
        
        frames.append(frame)
        
    cap.release()

    if len(frames)==0:
        raise ValueError("No frames were read from the video")
    
    return frames , fps , width , height




def save_video(frames , output_path , fps):
    """
    Saves frames as a video.

    Args:
        frames (list): list of frames (numpy arrays)
        output_path (str or Path)
        fps (float)
    """

    if len(frames) == 0:
        raise ValueError("No frames to save.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    height, width = frames[0].shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    for frame in frames:
        if frame.shape[:2] != (height, width):
            raise ValueError("Frame size mismatch detected.")
        writer.write(frame)

    writer.release()
        
