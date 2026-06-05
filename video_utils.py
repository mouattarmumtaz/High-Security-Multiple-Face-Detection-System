import cv2
import os

# ==========================================
# FILE: video_utils.py
# PURPOSE: Handles all video reading and writing operations.
# WHAT WE USE: OpenCV (cv2)
# WHY WE USE IT: 
#   1. cv2.VideoCapture: To open the input video and read it frame by frame.
#   2. cv2.VideoWriter: To stitch the processed frames back together into a final output video.
# ==========================================

def extract_frames(video_path):
    """
    Reads a video file and extracts all its frames.
    Returns the frames, frames per second (fps), width, and height.
    """
    # Open the video file
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise Exception(f"Error opening video file: {video_path}")
        
    frames = []
    
    # Get video properties to maintain original quality and speed
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Read frames until the video ends
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
        
    cap.release()
    return frames, fps, width, height

def create_video(frames, fps, width, height, output_path):
    """
    Takes a list of processed frames and saves them as a new video file.
    """
    # Use 'mp4v' codec to generate a standard .mp4 video file
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
    # Initialize the VideoWriter object
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Write each frame sequentially into the output file
    for frame in frames:
        out.write(frame)
        
    out.release()
