
import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
import av

st.set_page_config(
    page_title="Agriculture AI Detector",
    page_icon="🌱",
    layout="wide"
)

@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

st.title("🌱 Agriculture AI Detector")
st.write("Real-Time Agricultural Object Detection using YOLOv8")

st.success("AI Model Loaded Successfully!")

mode = st.radio(
    "Choose Detection Mode",
    ["📷 Live Webcam", "🖼️ Upload Image"],
    horizontal=True
)

if mode == "🖼️ Upload Image":
    uploaded_file = st.file_uploader(
        "Upload an agricultural image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        image_array = np.array(image)

        st.subheader("Original Image")
        st.image(image_array, use_container_width=True)

        if st.button("Detect Objects"):
            results = model.predict(
                image_array, conf=0.45, verbose=False
            )
            result = results[0]
            output = result.plot()

            st.subheader("Detection Result")
            st.image(
                cv2.cvtColor(output, cv2.COLOR_BGR2RGB),
                use_container_width=True
            )

            st.metric("Objects Detected", len(result.boxes))

            if len(result.boxes):
                st.subheader("Detected Objects")

                for box in result.boxes:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    name = model.names[class_id]
                    st.write(
                        f"{name} — {confidence * 100:.1f}% confidence"
                    )

else:
    class VideoProcessor(VideoProcessorBase):
        def __init__(self):
            self.model = model

        def recv(self, frame):
            image = frame.to_ndarray(format="bgr24")
            results = self.model.predict(
                image, conf=0.45, verbose=False
            )
            output = results[0].plot()
            return av.VideoFrame.from_ndarray(
                output, format="bgr24"
            )

    st.subheader("Live Camera Detection")
    st.info("Allow camera access when your browser asks for permission.")

    webrtc_streamer(
        key="agriculture-camera",
        video_processor_factory=VideoProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )

st.divider()
st.caption("Agriculture AI Detector | YOLOv8 + Python + OpenCV")
