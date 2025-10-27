#!/usr/bin/env python3
"""
build_dataset.py

PyTorch Dataset that reads the manifest.jsonl and loads each window .npz
Returns a dict: {
  "frames": Tensor (T,3,H,W) float32 [0,1] or normalized,
  "telemetry": Tensor (T,8) float32,
  "notes": str,
  "meta": { ... }
}
"""

import json
from pathlib import Path
import numpy as np
import argparse
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

DEFAULT_IMG_SIZE = (224, 224)

class MultimodalWindowDataset(Dataset):
    def __init__(self, manifest_path, windows_dir, img_size=(224,224), normalize=True, to_device=None):
        self.manifest_path = Path(manifest_path)
        self.windows_dir = Path(windows_dir)
        self.items = []
        with open(self.manifest_path, 'r') as f:
            for line in f:
                self.items.append(json.loads(line))
        self.img_size = img_size
        self.normalize = normalize
        # transforms applied per frame (PIL image)
        transform_list = [transforms.ToPILImage(), transforms.Resize(self.img_size), transforms.ToTensor()]
        if normalize:
            # standard ImageNet normalization (change if using CLIP)
            transform_list.append(transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]))
        self.transform = transforms.Compose(transform_list)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        npz_path = self.windows_dir / item['npz']
        data = np.load(npz_path, allow_pickle=True)
        frames = data['frames']  # (T,H,W,3) uint8
        telemetry = data['telemetry']  # (T,8)
        notes = data.get('notes', "")
        # convert frames to tensor (T,3,H,W)
        T = frames.shape[0]
        frame_tensors = []
        for t in range(T):
            im = frames[t]
            ft = self.transform(im)  # (3,H,W)
            frame_tensors.append(ft)
        frames_tensor = torch.stack(frame_tensors, dim=0)  # (T,3,H,W)
        telemetry_tensor = torch.tensor(telemetry, dtype=torch.float32)  # (T,7)
        return {
            "frames": frames_tensor,   # (T,3,H,W)
            "telemetry": telemetry_tensor,
            "notes": notes,
            "meta": {
                "id": item.get("id"),
                "video_id": item.get("video_id"),
                "start_frame": item.get("start_frame"),
                "end_frame": item.get("end_frame"),
                "npz": item.get("npz")
            }
        }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest_path", type=str, required=True, help="Path to the manifest.jsonl file")
    parser.add_argument("--windows_dir", type=str, required=True, help="Path to the directory containing window .npz files")
    args = parser.parse_args()
    ds = MultimodalWindowDataset(args.manifest_path, args.windows_dir, img_size=DEFAULT_IMG_SIZE)
    print("Length:", len(ds))
    sample = ds[0]
    print("frames shape:", sample['frames'].shape)
    print("telemetry shape:", sample['telemetry'].shape)
    print("notes:", sample['notes'])
