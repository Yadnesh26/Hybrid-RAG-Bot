import streamlit as st
import tempfile
import os # <-- Added for file extension handling
from rag_pipeline import RAGPipeline

# --- Page Configuration ---
st.set_page_config(
    page_title="🤖 Multi-Format QA Bot", # <-- UPDATED
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="expanded",
)

# --- Custom CSS (No changes) ---
st.markdown("""
<style>
/* General chat bubble styles */
[data-testid="chat-message-container"] {
    border-radius: 1.0rem !important;
    max-width: 75% !important; 
    margin-bottom: 0.5rem !important;
}
/* User's message row (align right) */
[data-testid="stChatMessage"]:has([data-testid="chat-avatar-user"]) {
    flex-direction: row-reverse !important;
    text-align: right !important;
}
/* Bot's message row (align left) */
[data-testid="stChatMessage"]:has([data-testid="chat-avatar-assistant"]) {
    flex-direction: row !important;
    text-align: left !important;
}
/* User message bubble (Right-aligned) */
[data-testid="chat-message-container"]:has([data-testid="chat-avatar-user"]) {
    background-color: #DDEEFE !important; 
    color: #1F1F1F !important;
    margin-left: auto !important;  
    margin-right: 0 !important;
}
/* Bot message bubble (Left-aligned) */
[data-testid="chat-message-container"]:has([data-testid="chat-avatar-assistant"]) {
    margin-left: 0 !important;   
    margin-right: auto !important;
}
/* Style the 'Show Sources' expander */
.st-emotion-cache-1f1f612 {
    border: 1px solid #D0D0D0 !important;
    border-radius: 0.5rem;
}
</style>
""", unsafe_allow_html=True)


# --- Title and Subheader ---
st.title("🤖 Multi-Format QA Bot") # <-- UPDATED
st.markdown("Chat with your files (PDF, CSV, XML) using the power of local LLMs, embeddings, and vision.") # <-- UPDATED


# --- Session State Management (No changes) ---
if "rag_pipeline" not in st.session_state:
    st.session_state.rag_pipeline = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "processed_filename" not in st.session_state:
    st.session_state.processed_filename = None

# --- Sidebar for File Upload ---
with st.sidebar:
    st.header("1. Upload Your File")
    # --- UPDATED: Added CSV and XML types ---
    uploaded_file = st.file_uploader(
        "Choose a file (PDF, CSV, XML)", 
        type=["pdf", "csv", "xml"]
    )
    
    process_button = st.button("Process File") # <-- UPDATED

    if process_button and uploaded_file:
        spinner_text = "Processing file... (Reading text, running OCR, and analyzing images. This may be very slow.)"
        with st.spinner(spinner_text):
            try:
                # --- UPDATED: Save temp file with original extension ---
                file_suffix = os.path.splitext(uploaded_file.name)[1]
                with tempfile.NamedTemporaryFile(delete=False, suffix=file_suffix) as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_file_path = tmp_file.name
                # --- END UPDATE ---

                st.session_state.rag_pipeline = RAGPipeline()
                
                # --- UPDATED: Call the new 'process_file' function ---
                success = st.session_state.rag_pipeline.process_file(tmp_file_path)
                
                os.remove(tmp_file_path)

                if success:
                    st.session_state.processed_filename = uploaded_file.name
                    st.session_state.messages = []
                    st.success(f"Successfully processed '{uploaded_file.name}'! You can now ask questions.")
                else:
                    st.session_state.rag_pipeline = None
                    st.error("Failed to extract text. This can happen with a corrupted file or if a required tool (like Tesseract for OCR) is not installed. See terminal for logs.")

            except Exception as e:
                st.session_state.rag_pipeline = None
                st.error(f"An error occurred during processing: {e}")
                if 'tmp_file_path' in locals() and os.path.exists(tmp_file_path):
                    os.remove(tmp_file_path)

    if st.session_state.processed_filename:
        st.info(f"Currently chatting with: **{st.session_state.processed_filename}**")
    
    st.divider()
    st.header("Tech Stack")
    # --- UPDATED: Added new loaders ---
    st.markdown("""
    **File Loaders:**
    - `pdfplumber` (PDFs)
    - `pandas` (CSVs)
    - `ElementTree` (XMLs)
    - `Tesseract` (OCR)
    **AI & Data:**
    - `Ollama (llama3.2)`
    - `Ollama (llava)`
    - `all-MiniLM-L6-v2`
    - `ChromaDB`
    - `LangChain`
    """)

# --- Main Chat Interface ---
for message in st.session_state.messages:
    avatar = "🧑‍💻" if message["role"] == "user" else "🤖"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])
        if "sources" in message:
            with st.expander("Show Sources"):
                for i, source in enumerate(message["sources"]):
                    st.info(f"Source {i+1}:\n\n" + source.replace("\n\n--- Page", "\n\n**--- Page**"))

GREETINGS = ["hi", "hello", "hey", "hii", "helo", "hiii"]

if prompt := st.chat_input("Ask a question about your file"): # <-- UPDATED
    if not st.session_state.rag_pipeline:
        st.warning("Please upload and process a file first.") # <-- UPDATED
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(prompt)

        # Greeting Logic
        if prompt.strip().lower() in GREETINGS:
            file_name = st.session_state.processed_filename
            response = f"Hello! Please ask me questions about **{file_name}** so I can assist you."
            
            with st.chat_message("assistant", avatar="🤖"):
                st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
        
        # RAG Logic
        else:
            with st.chat_message("assistant", avatar="🤖"):
                sources_container = {"data": []}
                
                def response_generator():
                    full_response = ""
                    try:
                        for event in st.session_state.rag_pipeline.query_stream(prompt):
                            if event["type"] == "sources":
                                sources_container["data"] = event["data"]
                            elif event["type"] == "chunk":
                                full_response += event["data"]
                                yield event["data"]
                            elif event["type"] == "error":
                                full_msg = event.get("data", "An unknown error occurred.")
                                full_response = full_msg
                                yield full_msg
                                break
                    except Exception as e:
                        full_response = f"An error occurred: {e}"
                        yield f"An error occurred: {e}"
                    
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": full_response,
                        "sources": sources_container["data"]
                    })
                
                st.write_stream(response_generator)