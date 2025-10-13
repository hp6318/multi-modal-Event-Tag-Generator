import streamlit as st
import os, json, hashlib, requests
import numpy as np
from decord import VideoReader, cpu
from PIL import Image
from io import BytesIO
from video_summary import query_video, tag_generation_prompt  # import your main functions
from utils.video_utils import get_video_frames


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

process_button = st.button("Process Video")

if process_button:
    if uploaded_file is not None:
        local_path = os.path.join(".cache", uploaded_file.name)
        os.makedirs(".cache", exist_ok=True)
        with open(local_path, "wb") as f:
            f.write(uploaded_file.read())
        video_path = local_path
        st.video(local_path)
    elif folder_path:
        video_path = folder_path
        # st.video(video_path)
    else:
        st.error("Please upload a video or enter a URL.")
        st.stop()

    st.info("Extracting frames ⏳ ...")
    video_path, frames_np, timestamps = get_video_frames(video_path, num_frames=128)
    frames_list = [Image.fromarray(frame) for frame in frames_np]
    
    st.write("Temporal sampling timestamps (s):")
    st.write(timestamps[:20])  # show first 20 timestamps
    st.write(timestamps[-20:])  # show last 20 timestamps

    st.info("Processing video with Qwen3... This may take a few minutes 🔄")
    tags = query_video(
        tag_generation_prompt,
        use_frames=True,
        selected_frames=frames_list,
        fps=10.0,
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
