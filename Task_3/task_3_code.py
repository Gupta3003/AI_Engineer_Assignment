import streamlit as st
from huggingface_hub import InferenceClient
import docx
import pdfplumber
import tempfile
import os
from dotenv import load_dotenv
import json

# Load API key from .env file
load_dotenv()
HF_API_KEY = os.getenv("HF_API_KEY")

# Hugging Face Inference Client
client = InferenceClient(
    model="fal-ai",
    token=HF_API_KEY
)

def extract_pdf_text(pdf_file):
    text = ""
    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"
    return text


def get_extracted_fields(text):
    prompt = f"""
You are an assistant extracting insurance report details.
Return only valid JSON with key-value pairs.

Example Format:
{{
  "PolicyNumber": "12345",
  "CustomerName": "John Doe",
  "DamageDescription": "Broken car windshield"
}}

Report Text:
{text}
"""

    response = client.chat.completions.create(
        model="mistralai/Mixtral-8x7B-Instruct-v0.1",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=600
    )

    result_text = response.choices[0].message["content"]

    # Safely parse JSON response
    try:
        extracted_data = json.loads(result_text)
    except:
        extracted_data = {}

    return extracted_data


def fill_template(template_path, extracted_data, output_path):
    doc = docx.Document(template_path)
    for p in doc.paragraphs:
        for key, value in extracted_data.items():
            if key in p.text:
                p.text = p.text.replace(key, str(value))
    doc.save(output_path)


st.title("📄 Insurance GLR Auto-Fill using Hugging Face 🤖")

template_file = st.file_uploader("Upload Template (.docx)", type=["docx"])
pdf_files = st.file_uploader("Upload Photo Report PDFs", type=["pdf"], accept_multiple_files=True)

if st.button("Generate Template") and template_file and pdf_files:
    st.info("Extracting PDF Data...")

    combined_text = ""
    for pf in pdf_files:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(pf.read())
            combined_text += extract_pdf_text(tmp.name)

    st.info("Processing Using Hugging Face Model...")
    extracted_data = get_extracted_fields(combined_text)

    if not extracted_data:
        st.error("Failed to extract key values! Try with another report or update template keys.")
    else:
        st.success("Fields Extracted Successfully!")

        with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp_out:
            fill_template(template_file, extracted_data, tmp_out.name)

            st.success("Report Generated Successfully!")
            st.download_button(
                "Download Filled DOCX",
                data=open(tmp_out.name, "rb").read(),
                file_name="filled_output.docx"
            )
