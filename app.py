import gradio as gr
import speech_recognition as sr
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize

# Download required NLTK data (run once)
nltk.download("punkt")
nltk.download("stopwords")

def convert_audio_to_text(audio_file):
    recognizer = sr.Recognizer()
    with sr.AudioFile(audio_file) as source:
        audio = recognizer.record(source)
    try:
        return recognizer.recognize_google(audio)
    except:
        return "Could not understand the audio."

def summarize_text(text):
    stop_words = set(stopwords.words("english"))
    words = word_tokenize(text)

    freq_table = {}
    for word in words:
        word = word.lower()
        if word.isalnum() and word not in stop_words:
            freq_table[word] = freq_table.get(word, 0) + 1

    sentences = sent_tokenize(text)
    sentence_scores = {}

    for sentence in sentences:
        for word, freq in freq_table.items():
            if word in sentence.lower():
                sentence_scores[sentence] = sentence_scores.get(sentence, 0) + freq

    summary_sentences = sorted(sentence_scores, key=sentence_scores.get, reverse=True)[:5]
    summary = " ".join(summary_sentences)
    return summary

def process_audio(audio):
    text = convert_audio_to_text(audio)
    if text == "Could not understand the audio.":
        return text, ""
    summary = summarize_text(text)
    return text, summary

interface = gr.Interface(
    fn=process_audio,
    inputs=gr.Audio(type="filepath", label="Upload Lecture Audio"),
    outputs=[
        gr.Textbox(label="Converted Text"),
        gr.Textbox(label="Generated Notes")
    ],
    title="Lecture Voice-to-Notes Generator",
    description="Upload lecture audio to generate summarized notes"
)

interface.launch()
