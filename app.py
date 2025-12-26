from flask import Flask, render_template, request, session, send_from_directory
import os
import subprocess
import nltk

import PyPDF2
import docx
from pptx import Presentation

from werkzeug.utils import secure_filename
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ------------------ NLTK SETUP ------------------
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# ------------------ FLASK APP ------------------
app = Flask(__name__)

# Local dev only
app.secret_key = "studybot-dev-key"

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# ------------------ OLLAMA ------------------
OLLAMA_PATH = r"C:\Users\vedan\AppData\Local\Programs\Ollama\ollama.exe"

# ------------------ TEXT EXTRACTION ------------------
def extract_text(file, filename):
    filename = filename.lower()

    if filename.endswith(".pdf"):
        reader = PyPDF2.PdfReader(file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
        return text

    elif filename.endswith(".docx"):
        doc = docx.Document(file)
        return "\n".join(p.text for p in doc.paragraphs)

    elif filename.endswith(".pptx"):
        prs = Presentation(file)
        text = ""
        for slide in prs.slides:
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    text += shape.text + "\n"
        return text

    return ""

# ------------------ SENTENCE SPLITTING ------------------
def split_into_sentences(text):
    return nltk.tokenize.sent_tokenize(text)

# ------------------ TF-IDF RETRIEVAL ------------------
def best_sentences(sentences, question, top_k=5):
    if not sentences:
        return []

    docs = sentences + [question]
    tfidf = TfidfVectorizer().fit_transform(docs)
    similarities = cosine_similarity(tfidf[-1], tfidf[:-1]).flatten()

    best_indices = similarities.argsort()[::-1][:top_k]
    return [sentences[i] for i in best_indices]

# ------------------ LLaMA-3 ANSWER GENERATION ------------------
def generate_answer_llama3(relevant_text, question):
    prompt = f"""
Answer the question using ONLY the document text below.
If the answer is not present, say: "Not found in document."

Document text:
{relevant_text}

Question:
{question}
"""

    result = subprocess.run(
        [OLLAMA_PATH, "run", "llama3"],
        input=prompt,
        text=True,
        capture_output=True
    )

    return result.stdout.strip()

# ------------------ ROUTES ------------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    uploaded_file = request.files["file"]
    question = request.form["question"]

    # Delete previous file for this session
    if "uploaded_file" in session:
        old_path = session["uploaded_file"]
        if os.path.exists(old_path):
            os.remove(old_path)

    # Save new file
    filename = secure_filename(uploaded_file.filename)
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    uploaded_file.save(file_path)

    session["uploaded_file"] = file_path

    # Extract text
    with open(file_path, "rb") as f:
        extracted_text = extract_text(f, filename)

    sentences = split_into_sentences(extracted_text)
    relevant_sentences = best_sentences(sentences, question, top_k=5)
    relevant_text = " ".join(relevant_sentences)

    answer = generate_answer_llama3(relevant_text, question)

    pdf_url = f"/uploads/{filename}"

    return render_template(
        "index.html",
        answer=answer,
        pdf_url=pdf_url
    )

@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

# ------------------ RUN ------------------
if __name__ == "__main__":
    app.run(debug=True)
