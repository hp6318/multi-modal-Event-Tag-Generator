import os

os.environ["CUDA_VISIBLE_DEVICES"] = "4,5"  # Set to the GPU IDs you want to use

from transformers import Qwen3VLMoeForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import torch
import math
from math import ceil
from PIL import Image
import numpy as np
import json
import re
import cv2
import hashlib
import requests
from PIL import Image
import decord
from decord import VideoReader, cpu


# default: Load the model on the available device(s)
model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
    "Qwen/Qwen3-VL-30B-A3B-Instruct", dtype="auto", device_map="auto"
)

processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-30B-A3B-Instruct")

tag_generation_prompt = """
You are an intelligent video analysis model. 
Given a driving or surveillance video, identify **key visual or motion events** and describe them briefly. 
Your response must be a list of structured tags, each grounded with the approximate timestamp in the format MM:SS.

Follow this format strictly:
[
  {"timestamp": "00:02", "event": "black sedan passed close by"},
  {"timestamp": "00:05", "event": "sudden brake"},
  {"timestamp": "00:10", "event": "unknown object on road"}
]

Rules:
- Use short, descriptive phrases for each event (max 10 words)
- Skip repetitive or uninformative moments
- If unsure about the time, estimate roughly
- Respond with JSON array only, nothing else.
"""

def get_frame_list(output_path, fraction=1):
    # Get all jpg files in the directory
    all_frames = sorted([f for f in os.listdir(output_path) if f.endswith('.png')])

    total_frames = len(all_frames)
    frames_to_keep = ceil(total_frames * fraction)

    # Calculate the step size to evenly distribute the selected frames
    step = total_frames // frames_to_keep

    # Select the frames
    selected_frames = all_frames[::step][:frames_to_keep]

    # Create the full paths for the selected frames
    frame_paths = [f"file://{os.path.join(output_path, frame)}" for frame in selected_frames]

    return frame_paths


def query_video(prompt, use_frames=True, frames_path="/datassd4/users/hardik/dev/vllm/data/frame2",fps = 10.0, selected_frames = None,video_path=None, save_json_path=None):
    if use_frames:
        if selected_frames is None:
            # Get the frames
            selected_frames = get_frame_list(frames_path)

        # Create messages structure for frames
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": selected_frames,
                        "sample_fps": fps,
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ]
    else:

        # Create messages structure for the entire video
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": f"file://{video_path}",
                        "max_pixels": 360 * 420,
                        "sample_fps": fps,
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ]

    print(f"Using {'frames' if use_frames else 'entire video'} for inference.")

    # Preparation for inference
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs, video_kwargs = process_vision_info([messages], return_video_kwargs=True,
                                                    image_patch_size=16,
                                                    return_video_metadata=True)
    
    if video_inputs is not None:
        video_inputs, video_metadatas = zip(*video_inputs)
        video_inputs, video_metadatas = list(video_inputs), list(video_metadatas)
    else:
        video_metadatas = None
    
    print(video_metadatas) # Debugging line to check video metadata
    
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        video_metadata=video_metadatas,
        **video_kwargs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to("cuda")

    # Inference
    with torch.no_grad():  # Use no_grad to save memory during inference
        generated_ids = model.generate(**inputs, max_new_tokens=1000)

    # Trim the generated output to remove the input prompt
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]

    # Decode the generated text
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]

    print(output_text)
    torch.cuda.empty_cache()
    
    # --- Try to extract JSON ---
    try:
        # Extract JSON from the model output if it's embedded in text
        json_match = re.search(r"\[.*\]", output_text, re.DOTALL)
        if json_match:
            tags_json = json.loads(json_match.group(0))
        else:
            print("⚠️ No valid JSON detected in model output.")
            tags_json = []
    except Exception as e:
        print(f"Error parsing JSON: {e}")
        tags_json = []

    # --- Save JSON to file if path provided ---
    if save_json_path:
        os.makedirs(os.path.dirname(save_json_path), exist_ok=True)
        with open(save_json_path, "w") as f:
            json.dump(tags_json, f, indent=4)
        print(f"✅ Saved tags to {save_json_path}")

    return tags_json

def get_front3_stitched_image(video_dir,frame_id):
    front_views = [
        np.array(Image.open(os.path.join(video_dir, f"FRONT_LEFT", f"{frame_id}.png"))),
        np.array(Image.open(os.path.join(video_dir, f"FRONT", f"{frame_id}.png"))),
        np.array(Image.open(os.path.join(video_dir, f"FRONT_RIGHT", f"{frame_id}.png"))),
    ]
    stitched_front = np.concatenate(front_views, axis=1)
    # resize the stitched image to 224x224
    stitched_front = Image.fromarray(stitched_front)

    return stitched_front

if __name__ == "__main__":

    json_path = "//datassd4/users/hardik/dev/vllm/output/0a74c27cf4e33634ee32825639fd4a83.json"

    # if video file (.mp4) is provided
    # query_video(tag_generation_prompt,use_frames=False,fps=10.0,video_path='/datassd4/users/hardik/dev/vllm/data/tail/scooter_cropped.mp4', save_json_path=json_path)

    # # if list of frames (either paths or PIL Images)
    video_dir = "/datassd4/users/hardik/dev/waymo_e2e/data/0a74c27cf4e33634ee32825639fd4a83"
    frame_ids = [f.split(".")[0] for f in os.listdir(os.path.join(video_dir, "FRONT")) if f.endswith(".png")]
    frame_ids = sorted(frame_ids)  # Sort the frame IDs to maintain order
    stitched_images = []
    for frame_id in frame_ids:
        front_img = get_front3_stitched_image(video_dir,frame_id)
        stitched_images.append(front_img)

    query_video(tag_generation_prompt,use_frames=True,fps=10.0,selected_frames=stitched_images, save_json_path=json_path)
