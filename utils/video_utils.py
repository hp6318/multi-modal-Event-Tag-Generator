import os
import numpy as np
import hashlib
import requests
from decord import VideoReader, cpu
from PIL import Image
import av

def download_video(url, dest_path):
    response = requests.get(url, stream=True)
    with open(dest_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8096):
            f.write(chunk)
    print(f"Video downloaded to {dest_path}")

def load_frames_from_folder(folder_path, num_frames=128, cache_dir='.cache'):
    image_files = sorted([
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ])
    
    if len(image_files) == 0:
        raise ValueError(f"No .png or .jpg files found in {folder_path}")

    total_frames = len(image_files)
    indices = np.linspace(0, total_frames - 1, num=num_frames, dtype=int)
    selected_files = [image_files[i] for i in indices]

    frames = np.stack([np.array(Image.open(f)) for f in selected_files])
    timestamps = np.linspace(0, 1, num=num_frames)  # normalize timestamps
    
    return frames, timestamps


def get_video_frames(video_path_or_folder, num_frames=128, cache_dir='.cache'):
    os.makedirs(cache_dir, exist_ok=True)
    video_hash = hashlib.md5(video_path_or_folder.encode('utf-8')).hexdigest()

    # If folder of images
    if os.path.isdir(video_path_or_folder):
        frames_cache_file = os.path.join(cache_dir, f'{video_hash}_{num_frames}_frames.npy')
        timestamps_cache_file = os.path.join(cache_dir, f'{video_hash}_{num_frames}_timestamps.npy')

        if os.path.exists(frames_cache_file) and os.path.exists(timestamps_cache_file):
            frames = np.load(frames_cache_file)
            timestamps = np.load(timestamps_cache_file)
        else:
            frames, timestamps = load_frames_from_folder(video_path_or_folder, num_frames=num_frames)
            np.save(frames_cache_file, frames)
            np.save(timestamps_cache_file, timestamps)
        
        return None, frames, timestamps

    # If video file or URL
    video_file_path = video_path_or_folder
    if video_path_or_folder.startswith('http://') or video_path_or_folder.startswith('https://'):
        video_file_path = os.path.join(cache_dir, f'{video_hash}.mp4')
        if not os.path.exists(video_file_path):
            download_video(video_path_or_folder, video_file_path)

    frames_cache_file = os.path.join(cache_dir, f'{video_hash}_{num_frames}_frames.npy')
    timestamps_cache_file = os.path.join(cache_dir, f'{video_hash}_{num_frames}_timestamps.npy')

    if os.path.exists(frames_cache_file) and os.path.exists(timestamps_cache_file):
        frames = np.load(frames_cache_file)
        timestamps = np.load(timestamps_cache_file)
        return video_file_path, frames, timestamps

    vr = VideoReader(video_file_path, ctx=cpu(0))
    total_frames = len(vr)
    indices = np.linspace(0, total_frames - 1, num=num_frames, dtype=int)
    frames = vr.get_batch(indices).asnumpy()
    
    # Approximate timestamps(from decord)
    raw_timestamps = np.array([vr.get_frame_timestamp(idx) for idx in indices])

    # get true total duration 
    with av.open(video_file_path) as container:
        duration_sec = float(container.duration / av.time_base)
    
    # rescale timestamps linearly to match real duration
    t_min, t_max = raw_timestamps.min(), raw_timestamps.max()
    timestamps = (raw_timestamps - t_min) / (t_max - t_min) * duration_sec

    np.save(frames_cache_file, frames)
    np.save(timestamps_cache_file, timestamps)

    return video_file_path, frames, timestamps
