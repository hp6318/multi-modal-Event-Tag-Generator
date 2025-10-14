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
import subprocess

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
        
        # --- File paths for the two videos ---
        temp_file_opencv = tempfile.mktemp(suffix=".mp4") # Video created by OpenCV
        temp_file_h264   = tempfile.mktemp(suffix=".mp4") # Video re-encoded by FFMPEG

        try:            
            # 1. Create the intermediate video using the basic, working codec ('mp4v' or 'MJPG')
            # 'mp4v' often works best for a container that ffmpeg can easily read.
            out = cv2.VideoWriter(
                temp_file_opencv, 
                cv2.VideoWriter_fourcc(*'mp4v'), # Use basic MPEG-4 Part 2
                raw_fps, 
                (width, height)
            )

            if not out.isOpened():
                st.error("CV2 VideoWriter failed to initialize. Cannot proceed with FFMPEG fix.")
                st.stop()
                
            for f in image_files:
                # Ensure frame is read in color (RGB) and converted to OpenCV's BGR
                frame = cv2.cvtColor(np.array(Image.open(f)), cv2.COLOR_RGB2BGR)
                out.write(frame)
            out.release()
            
            # 2. Use subprocess.call to re-encode to browser-compatible H.264
            # We use `libx264` codec for broad web compatibility.
            ffmpeg_command = f"ffmpeg -y -i {temp_file_opencv} -c:v libx264 -pix_fmt yuv420p {temp_file_h264}"
            
            # Run the command and capture output (optional)
            result = subprocess.run(ffmpeg_command.split(), capture_output=True, text=True)
            
            if result.returncode != 0:
                st.error(f"FFMPEG re-encoding failed! Error: {result.stderr}")
                st.stop()

            # 3. Display the final, browser-compatible video
            st.success("Preview video successfully generated")
            st.video(temp_file_h264)
            
        except Exception as e:
            st.error(f"An unexpected error occurred during processing: {e}")
            
        finally:
            # 4. Clean up BOTH temporary files
            if os.path.exists(temp_file_opencv):
                os.unlink(temp_file_opencv)
            if os.path.exists(temp_file_h264):
                os.unlink(temp_file_h264)
            st.cache_data.clear() # Optional: Clear cache to ensure files are released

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
