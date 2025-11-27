import os
import streamlit as st
import pandas as pd
from dotenv import load_dotenv
from azure.core.credentials import AzureKeyCredential
from azure.ai.textanalytics import TextAnalyticsClient # type: ignore
from wordcloud import WordCloud # type: ignore
import matplotlib.pyplot as plt # type: ignore
from fpdf import FPDF # type: ignore


# Load environment variables
load_dotenv()
ai_endpoint = os.getenv('AI_SERVICE_ENDPOINT')
ai_key = os.getenv('AI_SERVICE_KEY')


# Create Azure Text Analytics client
credential = AzureKeyCredential(ai_key)
ai_client = TextAnalyticsClient(endpoint=ai_endpoint, credential=credential)


# Analyze text function
def analyze_text(text):
    results = {}


    # Detect language
    detected_language = ai_client.detect_language(documents=[text])[0]
    results['Language'] = detected_language.primary_language.name


    # Analyze sentiment
    sentiment_analysis = ai_client.analyze_sentiment(documents=[text])[0]
    results['Sentiment'] = sentiment_analysis.sentiment
    results['Sentiment Score'] = {
        "Positive": sentiment_analysis.confidence_scores.positive,
        "Neutral": sentiment_analysis.confidence_scores.neutral,
        "Negative": sentiment_analysis.confidence_scores.negative
    }


    # Extract key phrases
    phrases = ai_client.extract_key_phrases(documents=[text])[0].key_phrases
    results['Key Phrases'] = phrases if phrases else ["None found"]


    # Recognize entities
    entities = ai_client.recognize_entities(documents=[text])[0].entities
    results['Entities'] = [(entity.text, entity.category) for entity in entities] if entities else ["None found"]


    # Recognize linked entities
    linked_entities = ai_client.recognize_linked_entities(documents=[text])[0].entities
    results['Linked Entities'] = [(linked_entity.name, linked_entity.url) for linked_entity in linked_entities] if linked_entities else ["None found"]


    return results


# Generate PDF report
def generate_pdf(text, analysis_results):
    pdf = FPDF()
    pdf.add_page()
   
    # Add title
    pdf.set_font("Arial", size=12, style='B')
    pdf.cell(200, 10, txt="Text Analysis Report", ln=True, align='C')


    # Add original text
    pdf.set_font("Arial", size=10)
    pdf.multi_cell(200, 10, txt="Original Text:\n" + text)


    # Add analysis results
    pdf.ln(10)
    pdf.set_font("Arial", size=12, style='B')
    pdf.cell(200, 10, txt="Analysis Results", ln=True)


    pdf.set_font("Arial", size=10)
    for key, value in analysis_results.items():
        pdf.ln(5)
        if isinstance(value, list):
            pdf.cell(200, 10, txt=f"{key}:")
            for item in value:
                if isinstance(item, tuple):
                    pdf.cell(200, 10, txt=f"  - {item[0]} ({item[1]})")
                else:
                    pdf.cell(200, 10, txt=f"  - {item}")
        else:
            pdf.cell(200, 10, txt=f"{key}: {value}")


    # Save PDF
    pdf_output = "analysis_report.pdf"
    pdf.output(pdf_output)


    return pdf_output


# Generate Word Cloud
def generate_wordcloud(key_phrases):
    wordcloud = WordCloud(width=800, height=400, background_color="white").generate(" ".join(key_phrases))
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.axis("off")
    st.pyplot(fig)


def main():
    st.title("Text Analysis with Azure Text Analytics")
   
    # File uploader
    uploaded_file = st.file_uploader("Upload a text file", type=["txt"])
   
    if uploaded_file is not None:
        text = uploaded_file.read().decode("utf-8")
        st.subheader("File Contents")
        st.write(text)


        if st.button("Analyze"):
            analysis_results = analyze_text(text)


            # Display results
            st.subheader("Analysis Results")
            for key, value in analysis_results.items():
                st.write(f"**{key}:**")
                if isinstance(value, list):
                    for item in value:
                        if isinstance(item, tuple):
                            st.write(f"- {item[0]} ({item[1]})")
                        else:
                            st.write(f"- {item}")
                else:
                    st.write(value)


            # Show word cloud for key phrases
            if analysis_results['Key Phrases']:
                st.subheader("Key Phrase Word Cloud")
                generate_wordcloud(analysis_results['Key Phrases'])


            # Option to download PDF
            if st.button("Download Report as PDF"):
                pdf_path = generate_pdf(text, analysis_results)
                with open(pdf_path, "rb") as pdf_file:
                    st.download_button(label="Download PDF", data=pdf_file, file_name="analysis_report.pdf", mime="application/pdf")


if __name__ == "__main__":
    main()





