import streamlit as st
import os
import pandas as pd
import PyPDF2
from gtts import gTTS
from io import BytesIO
from google import genai
from google.genai import types
from dotenv import load_dotenv

# Load environment variables

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Initialize Gemini client

client = genai.Client(api_key=GEMINI_API_KEY)

# Supported languages (extend as needed)

LANGUAGES = {
    "French": "fr",
    "Spanish": "es",
    "German": "de",
    "Hindi": "hi",
    "Chinese": "zh",
    "Arabic": "ar",
    "Japanese": "ja"
}

# Function to extract text from uploaded files

def extract_text(file):
    if file.name.endswith(".pdf"):
        reader = PyPDF2.PdfReader(file)
        text = ""
        for page in reader.pages:
            text += page.extract_text()
        return text

    elif file.name.endswith(".txt"):
        return file.read().decode("utf-8")

    elif file.name.endswith(".csv"):
        df = pd.read_csv(file)
        return " ".join(df.astype(str).values.flatten())

    elif file.name.endswith(".xlsx"):
        df = pd.read_excel(file)
        return " ".join(df.astype(str).values.flatten())

    else:
        st.error("Unsupported file format")
        return None

# Function to translate text using Gemini API

def translate_text(text, target_lang):
    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=f"Translate the following text into {target_lang}:\n\n{text}",
        config=types.GenerateContentConfig(
            temperature=0.3,
            max_output_tokens=1024
        )
    )
    return response.text

# Function to convert text to speech

def text_to_speech(text, lang_code):
    tts = gTTS(text=text, lang=lang_code)
    audio_bytes = BytesIO()
    tts.write_to_fp(audio_bytes)
    return audio_bytes

# Streamlit UI

st.title("🌍 Text Translator & Speech Synthesizer")
st.write("Translate text into multiple languages and listen to the audio output.")

# Input options
option = st.radio("Choose input method:", ["Enter text", "Upload file"])

if option == "Enter text":
    user_text = st.text_area("Enter text to translate:")
else:
    uploaded_file = st.file_uploader("Upload a file (PDF, TXT, CSV, XLSX)", type=["pdf", "txt", "csv", "xlsx"])
    if uploaded_file:
        user_text = extract_text(uploaded_file)
    else:
        user_text = None

# Language selection

target_language = st.selectbox("Select target language:", list(LANGUAGES.keys()))

if st.button("Translate"):
    if user_text:
        translated_text = translate_text(user_text, target_language)
        st.subheader("Translated Text")
        st.write(translated_text)

        # Convert to speech
        
        lang_code = LANGUAGES[target_language]
        audio_file = text_to_speech(translated_text, lang_code)

        st.audio(audio_file.getvalue(), format="audio/mp3")
        st.download_button("Download Audio", audio_file.getvalue(), file_name="translated_audio.mp3")
    else:
        st.error("Please provide text or upload a file.")
