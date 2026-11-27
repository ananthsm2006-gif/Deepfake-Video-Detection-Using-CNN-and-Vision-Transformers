import streamlit as st
import cv2
import torch
import numpy as np
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification



st.set_page_config(
    page_title="Deepfake Video Detector",
    page_icon="🎭",
    layout="wide"
)




st.title("🎭 Deepfake Video Detection")
st.subheader("Using CNN and Vision Transformer")

st.write(
    """
    Upload a video and the system will extract video frames,
    analyze the visual content and predict whether the video
    is REAL or FAKE.
    """
)



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.info(f"Running on: {device}")




@st.cache_resource
def load_model():

    
    model_name = "dima806/deepfake_vs_real_image_detection"

    processor = AutoImageProcessor.from_pretrained(model_name)

    model = AutoModelForImageClassification.from_pretrained(
        model_name
    )

    model.to(device)
    model.eval()

    return processor, model




try:

    processor, model = load_model()

    st.success("Deepfake detection model loaded successfully.")

    fake_index = next(
        (
            int(label_id)
            for label_id, label in model.config.id2label.items()
            if str(label).lower() == "fake"
        ),
        1
    )

except Exception as e:

    st.error("Model loading failed.")
    st.error(str(e))
    st.stop()



uploaded_video = st.file_uploader(
    "📁 Upload Video",
    type=["mp4", "avi", "mov", "mkv"]
)




st.sidebar.header("⚙️ Detection Settings")

num_frames = st.sidebar.slider(
    "Number of Frames",
    min_value=5,
    max_value=30,
    value=10
)

show_frames = st.sidebar.checkbox(
    "Show Extracted Frames",
    value=True
)




def extract_frames(video_path, number_of_frames):

    cap = cv2.VideoCapture(video_path)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fps = cap.get(cv2.CAP_PROP_FPS)

    if total_frames <= 0:
        cap.release()
        return [], fps

    frame_indices = np.linspace(
        0,
        total_frames - 1,
        number_of_frames,
        dtype=int
    )

    frames = []

    for index in frame_indices:

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))

        success, frame = cap.read()

        if success:

            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            frames.append(frame)

    cap.release()

    return frames, fps



def analyze_frame(frame):

    image = Image.fromarray(frame)

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1
        )[0]

        fake_probability = probabilities[fake_index].item()

        predicted_class = int(
            torch.argmax(probabilities).item()
        )

    return (
        predicted_class,
        float(fake_probability)
    )




def analyze_video(video_path):

    frames, fps = extract_frames(
        video_path,
        num_frames
    )

    if len(frames) == 0:

        return None, None, None, None

    results = []

    fake_probabilities = []

    for frame in frames:

        predicted_class, fake_probability = analyze_frame(
            frame
        )

        results.append(predicted_class)

        fake_probabilities.append(fake_probability)

    average_fake_probability = float(
        np.mean(fake_probabilities)
    )

    return (
        results,
        average_fake_probability,
        frames,
        fps
    )



if uploaded_video is not None:

    st.divider()

    st.subheader("🎬 Uploaded Video")

    st.video(uploaded_video)

    # Save uploaded video temporarily

    uploaded_video.seek(0)

    video_bytes = uploaded_video.read()

    temp_video = "uploaded_video.mp4"

    with open(temp_video, "wb") as file:

        file.write(video_bytes)

    

    if st.button(
        "🔍 Detect Deepfake",
        type="primary"
    ):

        with st.spinner(
            "Analyzing video... Please wait."
        ):

            results, fake_probability, frames, fps = analyze_video(
                temp_video
            )

        if results is None:

            st.error(
                "Unable to read the uploaded video."
            )

            st.stop()

        
        if show_frames:

            st.subheader(
                "🖼️ Extracted Video Frames"
            )

            columns = st.columns(5)

            for i, frame in enumerate(frames):

                with columns[i % 5]:

                    st.image(
                        frame,
                        caption=f"Frame {i + 1}",
                        width="stretch"
                    )

        
        st.divider()

        st.subheader("📊 Detection Result")

       

        fake_score = fake_probability * 100

        

        if fake_probability >= 0.5:

            result = "FAKE"

        else:

            result = "REAL"

       

        if result == "FAKE":

            st.error(
                f"🚨 RESULT: {result}"
            )

        else:

            st.success(
                f"✅ RESULT: {result}"
            )

        st.metric(
            "Fake Probability",
            f"{fake_score:.2f}%"
        )

        

        st.progress(
            min(fake_score / 100, 1.0)
        )

        
        st.subheader(
            "📌 Analysis Information"
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Frames Analyzed",
                len(frames)
            )

        with col2:

            st.metric(
                "Video FPS",
                f"{fps:.2f}"
            )

        with col3:

            st.metric(
                "Fake Probability",
                f"{fake_score:.2f}%"
            )




st.divider()

st.subheader("ℹ️ About This Project")

st.write(
    """
    This project demonstrates an AI-based approach for
    deepfake video analysis.

    The system extracts frames from an uploaded video and
    processes the frames using a Vision Transformer.

    A production-level deepfake detector should use a model
    trained specifically on deepfake datasets such as
    FaceForensics++, Celeb-DF or DFDC.
    """
)

st.caption(
    "Deepfake Video Detection using CNN and Vision Transformers"
)

