import streamlit as st
from dotenv import load_dotenv
import os
from PIL import Image, ImageDraw
from io import BytesIO
from azure.ai.vision.face import FaceClient
from azure.ai.vision.face.models import (
    FaceDetectionModel, FaceRecognitionModel,
    FaceAttributeTypeDetection01
)
from azure.core.credentials import AzureKeyCredential


# Load environment variables
load_dotenv()
cog_endpoint = os.getenv('AI_SERVICE_ENDPOINT')
cog_key = os.getenv('AI_SERVICE_KEY')


# Set up Azure Face Client
face_client = FaceClient(
    endpoint=cog_endpoint,
    credential=AzureKeyCredential(cog_key)
)


# Streamlit UI
st.set_page_config(page_title="Face Detector App", layout="centered")
st.title("🧠 Azure Face Detection Demo")
st.write("Upload a photo or use your camera to detect faces and facial attributes.")


# Upload or capture image
img_file = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])
if not img_file:
    img_file = st.camera_input("Or take a photo")


if img_file:
    image_bytes = img_file.getvalue()
    image = Image.open(BytesIO(image_bytes))
    st.image(image, caption="Original Image", use_column_width=True)


    with st.spinner("Detecting faces..."):
        features = [
            FaceAttributeTypeDetection01.HEAD_POSE,
            FaceAttributeTypeDetection01.OCCLUSION,
            FaceAttributeTypeDetection01.ACCESSORIES
        ]


        try:
            detected_faces = face_client.detect(
                image_content=image_bytes,
                detection_model=FaceDetectionModel.DETECTION01,
                recognition_model=FaceRecognitionModel.RECOGNITION01,
                return_face_id=False,
                return_face_attributes=features,
            )


            if detected_faces:
                st.success(f"{len(detected_faces)} face(s) detected.")
                draw = ImageDraw.Draw(image)


                for idx, face in enumerate(detected_faces):
                    r = face.face_rectangle
                    bbox = [(r.left, r.top), (r.left + r.width, r.top + r.height)]
                    draw.rectangle(bbox, outline="green", width=4)
                    draw.text((r.left, r.top - 10), f"Face {idx+1}", fill="green")


                    # Display face attributes
                    st.markdown(f"### 👤 Face {idx+1}")
                    st.write(f"- **Yaw:** {face.face_attributes.head_pose.yaw:.2f}")
                    st.write(f"- **Pitch:** {face.face_attributes.head_pose.pitch:.2f}")
                    st.write(f"- **Roll:** {face.face_attributes.head_pose.roll:.2f}")
                    occlusion = face.face_attributes.occlusion
                    st.write(f"- Forehead occluded: `{occlusion['foreheadOccluded']}`")
                    st.write(f"- Eyes occluded: `{occlusion['eyeOccluded']}`")
                    st.write(f"- Mouth occluded: `{occlusion['mouthOccluded']}`")
                    accessories = face.face_attributes.accessories
                    if accessories:
                        st.write("- Accessories:")
                        for acc in accessories:
                            st.write(f"  - `{acc.type}` (Confidence: {acc.confidence:.2f})")
                    else:
                        st.write("- No accessories detected.")


                st.image(image, caption="🖍️ Annotated Image", use_column_width=True)
            else:
                st.warning("No faces detected.")


        except Exception as e:
            st.error(f"Error: {str(e)}")





