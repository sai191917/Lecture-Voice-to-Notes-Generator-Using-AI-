import streamlit as st
import whisper
import openai
import tempfile
import os

# Load Whisper model
@st.cache_resource
def load_model():
    return whisper.load_model("base")

model = load_model()
openai.api_key = os.getenv("OPENAI_API_KEY")

st.title("🎧 Lecture Voice-to-Notes Generator")

st.write("Upload a lecture audio file and generate notes, quizzes, and flashcards.")

audio_file = st.file_uploader("Upload Lecture Audio", type=["mp3", "wav", "m4a"])

def generate_ai_content(text, mode):
    prompt_map = {
        "Notes": f"Summarize the following lecture into clear study notes:\n{text}",
        "Quiz": f"Create 5 quiz questions with answers from this lecture:\n{text}",
        "Flashcards": f"Create flashcards (Q&A format) from this lecture:\n{text}"
    }

    response = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt_map[mode]}]
    )

    return response.choices[0].message.content

if audio_file:
    with tempfile.NamedTemporaryFile(delete=False) as temp_audio:
        temp_audio.write(audio_file.read())
        temp_audio_path = temp_audio.name

    st.info("Transcribing audio...")
    result = model.transcribe(temp_audio_path)
    transcription = result["text"]

    st.subheader("📝 Transcribed Text")
    st.text_area("Lecture Text", transcription, height=200)

    option = st.selectbox(
        "Generate:",
        ["Notes", "Quiz", "Flashcards"]
    )

    if st.button("Generate Content"):
        with st.spinner("Generating..."):
            output = generate_ai_content(transcription, option)

        st.subheader(f"📚 Generated {option}")
        st.write(output)

    os.remove(temp_audio_path)

