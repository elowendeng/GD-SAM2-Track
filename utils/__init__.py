# utils/__init__.py

import os
import cv2
import shutil
from pathlib import Path
from tqdm import tqdm

from .common_utils import VisualizationConfig, CommonUtils
from .dictionary_model import DictionaryModel, ObjectInfo


def extract_frames_from_video(video_path, output_folder, sample_fps=6, 
                               start_frame=0, end_frame=None, 
                               image_format='jpg', quality=95, start_number=1):
    """
    Extract frames from video and save as image files (sampling by FPS)
    
    Args:
        video_path: Path to the video file
        output_folder: Path to the output folder
        sample_fps: Sampling frame rate (how many frames to extract per second)
        start_frame: Starting frame index (0-based)
        end_frame: Ending frame index (None means until the end)
        image_format: Image format (jpg, png, webp)
        quality: Image quality (0-100)
        start_number: Starting number for filename
        
    Returns:
        tuple: (number of frames saved, list of file names)
    """
    output_folder = Path(output_folder)
    if output_folder.exists():
        print(f"[extract_frames] Removing existing folder: {output_folder}")
        shutil.rmtree(output_folder, ignore_errors=True)
    # Create output folder
    output_folder.mkdir(parents=True, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video file: {video_path}")
    
    # Get video information
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    
    if end_frame is None or end_frame > total_frames:
        end_frame = total_frames
    
    # Calculate sampling interval (based on FPS)
    if video_fps > 0:
        frame_interval = int(video_fps / sample_fps)
    else:
        frame_interval = 1
    
    frame_interval = max(1, frame_interval)
    
    # Calculate estimated number of frames to extract
    duration = (end_frame - start_frame) / video_fps if video_fps > 0 else 0
    estimated_frames = int(duration * sample_fps)
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    # Configure image saving parameters
    if image_format.lower() in ['jpg', 'jpeg']:
        save_params = [cv2.IMWRITE_JPEG_QUALITY, max(0, min(100, quality))]
    elif image_format.lower() == 'png':
        compression = max(0, min(9, int(quality / 11.11)))
        save_params = [cv2.IMWRITE_PNG_COMPRESSION, compression]
    elif image_format.lower() == 'webp':
        save_params = [cv2.IMWRITE_WEBP_QUALITY, max(0, min(100, quality))]
    else:
        save_params = []
    
    frames_to_process = end_frame - start_frame
    
    # print(f"\n[Video2Frames] Starting video frame extraction...")
    # print(f"  Video: {video_path}")
    # print(f"  Video FPS: {video_fps:.2f}")
    # print(f"  Sampling FPS: {sample_fps}")
    # print(f"  Sampling interval: Extract 1 frame every {frame_interval} frames")
    # print(f"  Estimated frames to extract: {estimated_frames}")
    # print(f"  Output: {output_folder}")
    # print(f"  Format: {image_format.upper()}")
    # print("-" * 60)
    
    # Initialize tqdm with custom format
    pbar = tqdm(
        total=frames_to_process, 
        desc="Processing frames",
        unit="frame",
        bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}'
    )
    
    frame_count = 0
    saved_count = 0
    file_names = []
    
    while True:
        ret, frame = cap.read()
        if not ret or frame_count >= (end_frame - start_frame):
            break
        
        # Sample by FPS
        if frame_count % frame_interval == 0:
            frame_number = saved_count + start_number
            filename = f"{frame_number:05d}.{image_format}"
            filepath = os.path.join(output_folder, filename)
            cv2.imwrite(filepath, frame, save_params)
            saved_count += 1
            file_names.append(filename)
            
            # Update progress bar description with saved count
            pbar.set_postfix_str(f"saved: {saved_count}")
        
        # Update progress bar
        pbar.update(1)
        frame_count += 1
    
    pbar.close()
    cap.release()
    
    print("-" * 60)
    print(f"  Done! Extracted {saved_count} frames")
    print("-" * 60)
    
    return saved_count, file_names


__all__ = [
    'VisualizationConfig', 
    'CommonUtils',
    'DictionaryModel',
    'ObjectInfo',
    'extract_frames_from_video',
]