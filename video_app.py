import base64
import streamlit as st
import os, json, hashlib, requests
import numpy as np
from decord import VideoReader, cpu
from PIL import Image
from io import BytesIO
from video_summary import query_video, tag_generation_prompt  # import your main functions
from utils.video_utils import get_video_frames
import tempfile
import cv2

# -------------------------
# Streamlit app
# -------------------------
st.set_page_config(page_title="Video Tag Generator", layout="wide")
st.title("🎥 Video Event Tag Generator")

st.write("You can either upload a video or specify a folder path containing image frames (.jpg/.png).")

# --- Option 1: Upload video file
uploaded_file = st.file_uploader("Upload a video file", type=["mp4", "mov", "avi"])

# --- Option 2: Enter folder path (on server)
folder_path = st.text_input("Or enter folder path containing frames:")
selected_fps = None
if folder_path:
    selected_fps = st.number_input(
        "Enter FPS for frame playback/sampling:",
        min_value=1.0,
        max_value=60.0,
        value=10.0,
        step=0.5,
        format="%.2f"
    )

process_button = st.button("Process Video")

if process_button:
    if uploaded_file is not None:
        local_path = os.path.join(".cache", uploaded_file.name)
        os.makedirs(".cache", exist_ok=True)
        with open(local_path, "wb") as f:
            f.write(uploaded_file.read())
        video_path = local_path
        raw_fps = 10.0 # dummy placeholder
        st.video(local_path)
    elif folder_path:
        video_path = folder_path
        raw_fps = float(selected_fps) if selected_fps else 10.0
        
        #  Display preview video from frames
        st.info("Creating preview video from frames...")
        image_files = sorted([
            os.path.join(folder_path, f)
            for f in os.listdir(folder_path)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ])

        if len(image_files) == 0:
            st.error("No image frames found in the provided folder.")
            st.stop()

        first_frame = np.array(Image.open(image_files[0]))
        height, width = first_frame.shape[:2]
        
        temp_video_path_to_delete = None # Initialize cleanup variable

        try:
            # Use .mp4 as it's the most widely supported
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_video:
                temp_video_path_to_delete = tmp_video.name
                
                # Try 'mp4v' or 'XVID' again. 'mp4v' is MPEG-4 Part 2.
                # If your server has H.264 support, using 'X264' or 'avc1' is best.
                out = cv2.VideoWriter(
                    temp_video_path_to_delete, 
                    cv2.VideoWriter_fourcc(*'X264'), # Use 'mp4v'
                    raw_fps, 
                    (width, height)
                )
                
                for f in image_files:
                    frame = cv2.cvtColor(np.array(Image.open(f)), cv2.COLOR_RGB2BGR)
                    out.write(frame)
                out.release()
            
            # This is the standard, reliable way to display the video file
            st.video(temp_video_path_to_delete)
            
        finally:
            # We are NOT deleting the file here. If it plays now, the previous issue
            # was a file lock/deletion race condition. If it still doesn't play, 
            # the issue is the codec/file content itself.
            pass 
    else:
        st.error("Please upload a video or enter a URL.")
        st.stop()

    st.info("Extracting frames ⏳ ...")
    video_path, frames_np, timestamps, sampled_fps = get_video_frames(video_path, num_frames=128, fps=raw_fps)
    frames_list = [Image.fromarray(frame) for frame in frames_np]
    
    # st.write("Temporal sampling timestamps (s):")
    # st.write(timestamps[:20])  # show first 20 timestamps
    # st.write(timestamps[-20:])  # show last 20 timestamps

    st.info("Processing video with Qwen3... This may take a few minutes 🔄")
    tags = query_video(
        tag_generation_prompt,
        use_frames=True,
        selected_frames=frames_list,
        fps=sampled_fps,
        save_json_path="output/tags.json"
    )

    st.success("✅ Done! Tags generated.")
    st.subheader("Detected Tags")
    st.json(tags)

    # Optional pretty timeline
    st.markdown("### 🕒 Timeline of Events")
    for t in tags:
        st.markdown(f"**{t['timestamp']}** — {t['event']}")

    st.download_button(
        "Download Tags JSON",
        json.dumps(tags, indent=4),
        file_name="video_tags.json",
        mime="application/json"
    )
