import streamlit as st
from dotenv import load_dotenv
import os
from PIL import Image, ImageDraw
from azure.ai.vision.imageanalysis import ImageAnalysisClient
from azure.ai.vision.imageanalysis.models import VisualFeatures
from azure.core.credentials import AzureKeyCredential
import io




# --- Helper Functions ---
def annotate_lines(image: Image.Image, detected_text) -> Image.Image:
    draw = ImageDraw.Draw(image)
    color = 'cyan'
    for line in detected_text.blocks[0].lines:
        r = line.bounding_polygon
        rectangle = [(r[0].x, r[0].y), (r[1].x, r[1].y),
                     (r[2].x, r[2].y), (r[3].x, r[3].y)]
        draw.polygon(rectangle, outline=color, width=3)
    return image




def annotate_words(image: Image.Image, detected_text) -> Image.Image:
    draw = ImageDraw.Draw(image)
    color = 'magenta'
    for line in detected_text.blocks[0].lines:
        for word in line.words:
            r = word.bounding_polygon
            rectangle = [(r[0].x, r[0].y), (r[1].x, r[1].y),
                         (r[2].x, r[2].y), (r[3].x, r[3].y)]
            draw.polygon(rectangle, outline=color, width=2)
    return image




# --- Streamlit App ---
st.set_page_config(page_title="Azure Vision OCR", layout="wide")
st.title("🧠 Azure Vision By Shivam")
st.write("Upload an image and extract text using **Azure AI Vision**")


# Load .env if exists
load_dotenv()


# Sidebar for credentials
st.sidebar.header("🔐 Azure Credentials")
ai_endpoint = st.sidebar.text_input(
    "Azure AI Endpoint", os.getenv("AI_SERVICE_ENDPOINT", "")
)
ai_key = st.sidebar.text_input(
    "Azure AI Key", os.getenv("AI_SERVICE_KEY", ""), type="password"
)


uploaded_file = st.file_uploader("📤 Upload an Image", type=["jpg", "jpeg", "png"])


if uploaded_file and ai_endpoint and ai_key:
    try:
        # Initialize Azure client
        cv_client = ImageAnalysisClient(
            endpoint=ai_endpoint,
            credential=AzureKeyCredential(ai_key)
        )


        # Read image
        image_bytes = uploaded_file.read()
        image = Image.open(io.BytesIO(image_bytes))
        st.image(image, caption="Original Image", use_column_width=True)


        with st.spinner("Analyzing image..."):
            result = cv_client.analyze(
                image_data=image_bytes,
                visual_features=[VisualFeatures.READ]
            )


        if result.read is not None:
            st.subheader("📝 Extracted Text:")
            full_text = ""
            for line in result.read.blocks[0].lines:
                st.write(line.text)
                full_text += line.text + "\n"


            # Annotate images
            st.subheader("📦 Annotated Results")


            annotated_lines = annotate_lines(image.copy(), result.read)
            annotated_words = annotate_words(image.copy(), result.read)


            col1, col2 = st.columns(2)
            with col1:
                st.image(annotated_lines, caption="Lines Detected", use_column_width=True)
            with col2:
                st.image(annotated_words, caption="Words Detected", use_column_width=True)


            # Download full text
            st.download_button(
                label="💾 Download Extracted Text",
                data=full_text,
                file_name="extracted_text.txt",
                mime="text/plain"
            )


        else:
            st.warning("No text was detected in the image.")


    except Exception as e:
        st.error(f"⚠️ Error: {str(e)}")


else:
    st.info("Please provide your Azure credentials and upload an image to begin.")





