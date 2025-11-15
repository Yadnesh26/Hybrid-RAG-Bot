🤖 Ultimate Hybrid RAG QA Bot (Local, Private, Multi-Format)

This project is an advanced, multi-format (PDF, CSV, XML) Question-Answering (QA) chatbot that runs 100% locally on your machine.

It features an "Ultimate Hybrid RAG Pipeline" that uses a "Smart Router" to intelligently decide between Tesseract (fast OCR) and a multimodal vision model (LLaVA) to analyze text, scanned documents, charts, and images.

This ensures maximum accuracy for complex documents, all while being completely free and 100% private (no data ever leaves your computer).

🚀 Key Features

100% Local & Private: All models (LLMs, Embeddings, Vision) run on your machine using Ollama. No API keys, no data-sharing, and it works completely offline.

Multi-Format Loader: Ingests and understands:

PDFs: Handles digital text, scanned text (via OCR), and charts/images (via Vision).

CSVs: A pandas-based loader for tabular data.

XMLs: An ElementTree-based loader for structured data.

"Smart Router" PDF Processing: This is the core of the project. For PDF pages with no digital text, it:

Runs a "Test": First, it tries fast Tesseract (OCR).

Makes a "Decision": It checks the amount of text found.

Routes to the Best Tool:

If it finds a lot of text, it's a scanned document. It uses the fast Tesseract text.

If it finds little text, it's a chart, diagram, or photo. It discards the "garbage" OCR and routes the page to LLaVA (Vision) for a slow but highly-accurate description.

"Data Analyst" LLM: The RAG prompt empowers the llama3.2 model to perform reasoning, math, and analysis (e.g., "Which game was most balanced?"), not just fact-checking.

Streaming UI: The Streamlit frontend streams responses token-by-token for a polished, fast user experience.

🛠️ Tech Stack

LLMs: Ollama (llama3.2 for text, llava for vision)

Frontend: Streamlit

Backend: LangChain, Python

Data Loaders: pdfplumber, pandas, xml.etree.ElementTree

OCR: Tesseract

Embeddings: HuggingFaceEmbeddings (all-MiniLM-L6-v2)

Vector DB: ChromaDB (in-memory)

🔧 Installation & Setup

1. Prerequisites (Crucial!)

This project has two non-Python dependencies that must be installed first.

Ollama:

Download and install Ollama from ollama.ai.

Run the following commands in your terminal to pull the required models:

ollama pull llama3.2


ollama pull llava


Tesseract (for OCR):

Windows: Download the installer from here. Make sure to add it to your system's PATH during installation.

macOS: brew install tesseract

Linux: sudo apt update && sudo apt install tesseract-ocr

2. Python Setup

Clone the repository:

git clone [https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git](https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git)
cd YOUR_REPO_NAME


Create and activate a virtual environment:

python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate


Install all Python packages:

pip install -r requirements.txt


▶️ How to Run

Make sure your Ollama application is running in the background.

Activate your virtual environment (venv).

Run the Streamlit app:

streamlit run app.py


Your browser will open to http://localhost:8501.

🧪 How to Test (Using the test_datasets folder)

I have included a folder of test files, each designed to check a different part of our hybrid pipeline.

simple_text_test.pdf

Tests: The fast, Digital Text path.

Ask: "What is a hard real-time system?"

tabular_data_test.csv

Tests: The CSV Loader (pandas) and Data Analyst prompt.

Ask: "Which game has the highest Global_Sales?"

graph_test.xml

Tests: The XML Loader and the Data Analyst prompt on perfect, clean data.

Ask: "Which game had the most balanced sales across NA, EU, and JP?"

flowchart_test.pdf

Tests: The "Smart Router" -> LLaVA (Vision) path for complex diagrams.

Ask: "Explain the data flow. What do the Client Devices send to the Central Aggregation Server?"

sunset_img_test.pdf

Tests: The "Pure Image Fallback" (Tesseract fails -> LLaVA describes the photo).

Ask: "What is this document about?"
