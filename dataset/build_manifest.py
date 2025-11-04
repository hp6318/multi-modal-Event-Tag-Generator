#!/usr/bin/env python3
"""
build_manifest.py

Scan a dataset directory where each video has its own folder containing:
 - frames/             (frame_00000.png ... frame_N.png)
 - telemetry.npz       (np.array shape (N_frames, 7): x,y,z,vx,vy,ax,ay)
 - notes.json          (list of {"timestamp": float, "text": str}, optional)

Produces:
 - windows/*.npz      (each with frames (T,H,W,3), telemetry (T,7), notes (string), start_frame, end_frame)
 - manifest.jsonl     (one JSON per window)
"""

import os
import json
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

def load_notes(notes_path):
    if not notes_path.exists():
        return []
    with open(notes_path, 'r') as f:
        data = json.load(f) # list of dicts, each with "timestamp" and "note"
    
    if not isinstance(data, list):
        print(f"Warning: notes file {notes_path} does not contain a list")
        return []

    return data

def make_windows_for_video(video_folder: Path, out_dir: Path,
                           fps: int=10, window_sec: float=2.0, stride_sec: float=None,
                           frame_glob="*.png"):
    """
    video_folder contains frames/, telemetry.npz, notes.json
    Returns list of manifest entries for this video.
    """
    video_id = video_folder.name
    
    frames_dir_frontRight = video_folder / "FRONT_RIGHT"
    frames_dir_frontLeft = video_folder / "FRONT_LEFT"  
    frames_dir_front= video_folder / "FRONT"  
    
    telemetry_path = video_folder / f"{video_id}.npz"
    notes_path = video_folder / "observer_notes_with_criticisms" / f"{video_id}.json" 

    if not frames_dir_frontRight.exists() or not frames_dir_frontLeft.exists() or not frames_dir_front.exists() or not telemetry_path.exists() or not notes_path.exists():
        print(f"Skipping {video_folder}: missing frames or telemetry or notes")
        return []

    # list frames sorted (assumes filenames are zero-padded)
    frame_files_frontRight = sorted([p for p in frames_dir_frontRight.glob(frame_glob)])
    frame_files_frontLeft = sorted([p for p in frames_dir_frontLeft.glob(frame_glob)])
    frame_files_front = sorted([p for p in frames_dir_front.glob(frame_glob)])
    n_frames = len(frame_files_frontRight) 
    
    # load telemetry data
    '''
        Keys: ['future_traj', 'past_traj', 'past_vel', 'past_acc', 'intent']
        Shapes: (N, 3), (N, 3), (N, 2), (N, 2), (N,)
    '''
    telemetry_data = np.load(telemetry_path) 
    
    if telemetry_data['past_traj'].shape[0] != n_frames:
        print(f"Warning: telemetry frames {telemetry_data['past_traj'].shape[0]} != video frames {n_frames} in {video_folder}")

    # load observer notes
    notes = load_notes(notes_path) # list of dicts with "timestamp" and "note"

    window_frames = int(window_sec * fps)
    stride_frames = int((stride_sec if stride_sec is not None else window_sec) * fps)

    out = []
    n_windows = max(0, (n_frames - window_frames) // stride_frames + 1)
    for w in range(n_windows):
        start = w * stride_frames
        end = start + window_frames
        if end > n_frames:
            break
        # read frames into numpy array (T,H,W,3) as uint8 RGB
        frames = []
        for i in range(start, end):
            im_frontRight = Image.open(frame_files_frontRight[i]).convert("RGB")
            im_frontLeft = Image.open(frame_files_frontLeft[i]).convert("RGB")
            im_front = Image.open(frame_files_front[i]).convert("RGB")
            im_width, im_height = im_frontRight.size
            new_im = Image.new('RGB', (im_width * 3, im_height))
            new_im.paste(im_frontLeft, (0, 0))
            new_im.paste(im_front, (im_width, 0))
            new_im.paste(im_frontRight, (im_width * 2, 0))
            frames.append(np.asarray(new_im))
    
        frames_np = np.stack(frames, axis=0)  # (T,H,W,3)

        telemetry_seg = loadTelemetrySegment(telemetry_data,start,end) # (T,8)

        # collect notes overlapping window (timestamp in seconds)
        start_sec = start / fps
        end_sec = end / fps
        notes_in_window = [n["note"] for n in notes if (convertTimeToSec(n.get("timestamp", "0:00")) >= start_sec and convertTimeToSec(n.get("timestamp", "0:00")) < end_sec)]
        notes_text = " ; ".join(notes_in_window) if notes_in_window else ""

        # save .npz named by video and window index
        out_file = f"{video_folder.name}_w{w:04d}.npz"
        out_path = out_dir / out_file
        np.savez_compressed(str(out_path),
                            frames=frames_np.astype(np.uint8),
                            telemetry=np.asarray(telemetry_seg, dtype=np.float32),
                            notes=notes_text,
                            start_frame=int(start),
                            end_frame=int(end),
                            video_id=video_folder.name)
        manifest_entry = {
            "id": f"{video_folder.name}_w{w:04d}",
            "video_id": video_folder.name,
            "npz": str(out_file),
            "start_frame": int(start),
            "end_frame": int(end),
            "start_sec": float(start_sec),
            "end_sec": float(end_sec),
            "notes": notes_text
        }
        out.append(manifest_entry)
    return out

def convertTimeToSec(time_str):
    """Convert time string 'MM:SS' or 'HH:MM:SS' to seconds (float)."""
    parts = time_str.split(':')
    parts = [float(p) for p in parts]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    elif len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    else:
        return 0.0

def loadTelemetrySegment(telemetry_data, start_frame, end_frame):
    '''
        Keys: ['future_traj', 'past_traj', 'past_vel', 'past_acc', 'intent']
        Shapes: (N, 3), (N, 3), (N, 2), (N, 2), (N,)
    '''
    trajectory = telemetry_data['future_traj'][start_frame:end_frame]  # (T, 3)
    velocity = telemetry_data['past_vel'][start_frame:end_frame]      # (T, 2)
    acceleration = telemetry_data['past_acc'][start_frame:end_frame]  # (T, 2)
    intent = np.expand_dims(telemetry_data['intent'], axis=1)[start_frame:end_frame]          # (T, 1)
    telemetry_segment = np.concatenate([trajectory, velocity, acceleration, intent], axis=1)  # (T, 8)
    return telemetry_segment

def build_manifest(data_root, out_root, fps=10, window_sec=2.0, stride_sec=None, frame_glob="*.png"):
    data_root = Path(data_root)
    out_root = Path(out_root)
    windows_dir = out_root / "windows"
    windows_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "manifest.jsonl"

    all_entries = []
    # iterate subfolders
    for video_folder in sorted([p for p in data_root.iterdir() if p.is_dir()][:10]):
        print("Processing", video_folder.name)
        entries = make_windows_for_video(video_folder, windows_dir, fps=fps,
                                         window_sec=window_sec, stride_sec=stride_sec,
                                         frame_glob=frame_glob)
        all_entries.extend(entries)

    # write manifest lines
    with open(manifest_path, 'w') as mf:
        for e in all_entries:
            mf.write(json.dumps(e) + "\n")
    print(f"Done. Wrote {len(all_entries)} windows to {windows_dir} and manifest {manifest_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True, help="Root dir containing per-video subfolders")
    parser.add_argument("--out_root", type=str, required=True, help="Output root for windows and manifest")
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--window_sec", type=float, default=2.0)
    parser.add_argument("--stride_sec", type=float, default=None, help="If None, stride = window_sec (non-overlap)")
    parser.add_argument("--frame_glob", type=str, default="*.png")
    args = parser.parse_args()
    build_manifest(args.data_root, args.out_root, fps=args.fps, window_sec=args.window_sec,
                   stride_sec=args.stride_sec, frame_glob=args.frame_glob)
