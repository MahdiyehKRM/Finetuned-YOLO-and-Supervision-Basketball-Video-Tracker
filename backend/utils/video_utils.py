import cv2
from typing import List, Any
import os


def read_video(video_path: str) -> tuple[List[Any], float]:
    """
    Reads a video and returns frames and the FPS.

    Returns:
        frames (List[Any]): List of video frames.
        fps (float): Frames per second of the input video.
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)  # Get original FPS
    frames: List[Any] = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)

    cap.release()
    return frames, fps


def save_video(
    output_video_frames: List[Any],
    output_video_path: str,
    fps: float
):
    """
    Saves video frames to a file at the specified FPS.
    """
    if not os.path.exists(os.path.dirname(output_video_path)):
        os.makedirs(os.path.dirname(output_video_path))

    height, width = output_video_frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    for frame in output_video_frames:
        out.write(frame)

    out.release()
