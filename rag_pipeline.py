import pdfplumber
import tempfile
import logging
import base64
import io
import os
import pandas as pd
import xml.etree.ElementTree as ET

from langchain_ollama import OllamaLLM
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage

try:
    import pytesseract
    from PIL import Image
    logger = logging.getLogger(__name__)
    logger.info("pytesseract and PIL imported successfully.")
except ImportError:
    logger = logging.getLogger(__name__)
    logger.error("pytesseract or PIL not installed. Please install them with 'pip install pytesseract pillow'")
    pass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- CONSTANTS ---
OCR_TEXT_THRESHOLD = 200 # Min characters for Tesseract to be considered "successful" on a text page
DIGITAL_TEXT_THRESHOLD = 500 # Min characters to consider a page "digital" vs "scanned"


# --- HELPER FUNCTION (for PDF Image processing) ---
def get_image_base64(image: Image.Image) -> str:
    """Converts a PIL Image object to a base64 encoded string."""
    try:
        buffered = io.BytesIO()
        image.save(buffered, format="PNG") # Use PNG for lossless conversion
        img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
        return img_str
    except Exception as e:
        logger.error(f"Error converting PIL image to base64: {e}")
        return ""
# --- END HELPER FUNCTION ---


class RAGPipeline:
    """
    A complete RAG (Retrieval-Augmented Generation) pipeline.
    Architecture: Multi-loader (PDF, CSV, XML) with a Hybrid PDF Processor.
    PDF Processor uses a "Smart Router" to decide between Tesseract (fast OCR) 
    and LLaVA (slow Vision) based on content.
    """
    
    def __init__(self, ollama_model="llama3.2", embedding_model="sentence-transformers/all-MiniLM-L6-v2", k_retriever=5, ollama_vision_model="llava"):
        """
        Initializes the RAG pipeline components.
        """
        logger.info("Initializing RAGPipeline...")
        
        # Initialize the main TEXT LLM
        try:
            self.llm = OllamaLLM(model=ollama_model)
            self.llm.invoke("Hello") 
            logger.info(f"Ollama LLM ('{ollama_model}') initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize Ollama LLM: {e}")
            raise

        # Initialize the VISION LLM
        try:
            self.vision_llm = OllamaLLM(model=ollama_vision_model).bind(images=[])
            TEST_IMAGE_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
            self.vision_llm.invoke("Describe this image: ", images=[TEST_IMAGE_BASE64]) # Test call
            logger.info(f"Ollama Vision LLM ('{ollama_vision_model}') initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize Ollama Vision LLM: {e}")
            raise

        # Initialize the Embedding Model
        try:
            self.embedder = HuggingFaceEmbeddings(
                model_name=embedding_model,
                model_kwargs={'device': 'cpu'}
            )
            logger.info(f"HuggingFace Embeddings ('{embedding_model}') initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize HuggingFace Embeddings: {e}")
            raise

        # Initialize the Text Splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150,
            length_function=len,
        )
        logger.info("RecursiveCharacterTextSplitter initialized.")

        self.vector_store = None
        self.retriever = None
        self.k_retriever = k_retriever

        # --- "Data Analyst" Prompt (for Llama 3.2) ---
        self.prompt_template = PromptTemplate(
            template="""
<s>[INST] You are a helpful data analyst.
Use the following provided context to answer the user's question.
If the user asks a question that requires analysis, reasoning, or math (like 'most', 'best', 'compare', or 'most balanced'), you **must** perform that reasoning.
Use the data in the context to form a new conclusion.
If the context *still* does not contain the data needed, you may state: "The document does not contain the data to answer this question."

**Context:**
{context}

**Question:**
{question}

**Answer:**
[/INST]
""",
            input_variables=["context", "question"]
        )
        
        # --- NEW "Fact-Checker" Vision prompt (for LLaVA) ---
        self.vision_prompt_template = """
You are a data extraction assistant.
Your *only* task is to read the text and data from the provided image.
- Read all text on the image, including titles, labels, and legends.
- If it is a chart or graph, extract the data points as precisely as possible (e.g., "Game: Wii Sports, NA_Sales: ~41 million").
- Do *not* add any interpretation, opinions, or information that is not *visually present* in the image.
- Do *not* invent concepts like "expertise" or "difficulty."
- Stick *only* to the facts.

DATA:
"""
        # --- END NEW VISION PROMPT ---
        
        logger.info("RAGPipeline initialization complete.")

    # --- LOADER: PDF (Hybrid: Text, OCR, Vision) ---
    def _load_pdf(self, file_path: str) -> str:
        """
        Private loader for PDF files using the "Smart Router" hybrid approach.
        
        """
        logger.info("Using PDF Hybrid Loader (Text/OCR/Vision)...")
        full_text = ""
        try:
            with pdfplumber.open(file_path) as pdf:
                for i, page in enumerate(pdf.pages):
                    page_number_text = f"\n\n--- Page {i+1} ---\n\n"
                    page_processed = False
                    
                    # --- PATH 1: DIGITAL TEXT (Fast) ---
                    page_text = page.extract_text()
                    
                    # --- FIX: We check for a *high* amount of text to be considered "digital" ---
                    if page_text and len(page_text.strip()) > DIGITAL_TEXT_THRESHOLD:
                        logger.info(f"Page {i+1}: Found substantial digital text. Extracting text and images.")
                        full_text += page_number_text + page_text
                        page_processed = True
                        
                        # Also extract *embedded* images from this text page
                        images_on_page = page.images
                        if images_on_page:
                            logger.info(f"Page {i+1}: Found {len(images_on_page)} embedded images. Describing with LLaVA...")
                            for j, img in enumerate(images_on_page):
                                try:
                                    image_bytes = img["stream"].get_data()
                                    pil_image = Image.open(io.BytesIO(image_bytes))
                                    img_base64 = get_image_base64(pil_image)
                                    if not img_base64: continue
                                    
                                    # --- Use NEW stricter prompt ---
                                    vision_response = self.vision_llm.invoke(self.vision_prompt_template, images=[img_base64])
                                    image_description = f"\n\n--- Image {j+1} on Page {i+1} Description ---\n{vision_response}\n--- End of Image Description ---\n\n"
                                    full_text += image_description
                                except Exception as img_e:
                                    logger.error(f"Error processing embedded image {j} on page {i+1}: {img_e}")
                    
                    # --- PATH 2: SCANNED/IMAGE PAGE (Smart Router) ---
                    # This now correctly catches pages with *minimal* digital text (like our graph)
                    if not page_processed:
                        logger.warning(f"Page {i+1}: No substantial digital text found. Running 'Smart Router' (Tesseract > LLaVA)...")
                        try:
                            page_image = page.to_image(resolution=300).original 
                            
                            # Step 1: Run Fast OCR (The "Test")
                            ocr_text = pytesseract.image_to_string(page_image, lang='eng')
                            
                            # Step 2: The "Decision"
                            if ocr_text and len(ocr_text.strip()) > OCR_TEXT_THRESHOLD:
                                # Path 2a: It's a Text-Based Scan
                                logger.info(f"Smart Router (Page {i+1}): OCR text is substantial. Using Tesseract (Fast).")
                                full_text += page_number_text + ocr_text
                            else:
                                # Path 2b: It's a Chart, Photo, or Garbage OCR
                                logger.info(f"Smart Router (Page {i+1}): OCR text minimal. Using LLaVA (Slow).")
                                
                                # Step 3: Run Slow Vision (The "Fix")
                                img_base64 = get_image_base64(page_image)
                                if img_base64:
                                    # --- Use NEW stricter prompt ---
                                    vision_response = self.vision_llm.invoke(self.vision_prompt_template, images=[img_base64])
                                    image_description = f"\n\n--- Full Page Image Description (Page {i+1}) ---\n{vision_response}\n--- End of Image Description ---\n\n"
                                    full_text += image_description
                                else:
                                    logger.error(f"Failed to convert page {i+1} to base64 for LLaVA.")

                        except Exception as ocr_error:
                            logger.error(f"OCR/Vision fallback failed for page {i+1}: {ocr_error}")
                            if "Tesseract is not installed" in str(ocr_error):
                                raise ocr_error # Re-raise to be caught by main function
            
            return full_text
        except Exception as e:
            logger.error(f"Error loading PDF: {e}")
            if "Tesseract is not installed" in str(e):
                raise e
            return ""

    # --- LOADER: CSV ---
    def _load_csv(self, file_path: str) -> str:
        """Private loader for CSV files."""
        logger.info("Using CSV Loader...")
        try:
            df = pd.read_csv(file_path)
            # Convert the entire dataframe to a string, which is good for RAG
            return df.to_string()
        except Exception as e:
            logger.error(f"Error loading CSV: {e}")
            return ""

    # --- LOADER: XML ---
    def _load_xml(self, file_path: str) -> str:
        """Private loader for XML files."""
        logger.info("Using XML Loader...")
        try:
            tree = ET.parse(file_path)
            root = tree.getroot()
            # Iterate through all elements and join their text
            all_text = " ".join(elem.text for elem in root.iter() if elem.text and elem.text.strip())
            return all_text
        except Exception as e:
            logger.error(f"Error loading XML: {e}")
            return ""

    # --- MAIN PROCESSING FUNCTION (THE "ROUTER") ---
    def process_file(self, file_path: str) -> bool:
        """
        Processes a file, extracts text, chunks it, and builds a vector store.
        This function now routes to the correct loader based on file type.
        
        """
        logger.info(f"Processing file: {file_path}")
        
        try:
            file_extension = os.path.splitext(file_path)[1].lower()
            
            full_text = ""
            if file_extension == ".pdf":
                full_text = self._load_pdf(file_path)
            elif file_extension == ".csv":
                full_text = self._load_csv(file_path)
            elif file_extension == ".xml":
                full_text = self._load_xml(file_path)
            else:
                logger.error(f"Unsupported file type: {file_extension}")
                return False
            
            if not full_text:
                logger.error("No text extracted from the file after all attempts.")
                return False

            logger.info(f"File text & image extraction complete. Total characters: {len(full_text)}")

            # --- UNIVERSAL PIPELINE (Chunk, Embed, Store) ---
            # This logic is now shared by all loaders.
            
            # 1. Chunk the Text
            text_chunks = self.text_splitter.split_text(full_text)
            logger.info(f"Text split into {len(text_chunks)} chunks.")

            # 2. Create LangChain Document objects
            documents = [Document(page_content=chunk) for chunk in text_chunks]

            # 3. Generate Embeddings and create Vector Store
            logger.info("Generating embeddings and creating in-memory vector store...")
            self.vector_store = Chroma.from_documents(
                documents=documents,
                embedding=self.embedder
            )
            logger.info("Vector store created successfully.")

            # 4. Initialize the Retriever
            self.retriever = self.vector_store.as_retriever(
                search_kwargs={"k": self.k_retriever}
            )
            logger.info(f"Retriever initialized with k={self.k_retriever}.")
            
            return True
        
        except Exception as e:
            if "Tesseract is not installed" in str(e):
                 logger.critical("TESSERACT NOT FOUND. Please install Tesseract OCR on your system and ensure it's in your PATH.")
            logger.error(f"Error processing file: {e}")
            return False

    # --- QUERY FUNCTION (No changes) ---
    def query_stream(self, question: str):
        """
        Answers a question based on the processed file, yielding the response as a stream.
        This function remains unchanged as it just queries the vector store.
        """
        if not self.retriever:
            yield {"type": "error", "data": "Error: Please process a file first."}
            return

        logger.info(f"Received query: '{question}'")
        
        try:
            # 1. Retrieve Relevant Chunks
            logger.info("Retrieving relevant chunks...")
            relevant_chunks_docs = self.retriever.invoke(question)
            
            if not relevant_chunks_docs:
                logger.warning("No relevant chunks found.")
                yield {"type": "error", "data": "I cannot find the answer in the provided document."}
                return

            source_chunks = [doc.page_content for doc in relevant_chunks_docs]
            context_str = "\n\n".join(source_chunks)
            logger.info(f"Retrieved {len(source_chunks)} chunks.")

            # Yield the sources first
            yield {"type": "sources", "data": source_chunks}

            # 2. Format the Prompt
            formatted_prompt = self.prompt_template.format(
                context=context_str,
                question=question
            )

            # 3. Generate Answer with LLM Stream
            logger.info("Generating answer with LLM stream...")
            for chunk in self.llm.stream(formatted_prompt):
                yield {"type": "chunk", "data": chunk}
            
            logger.info("LLM stream complete.")

        except Exception as e:
            logger.error(f"Error during query processing: {e}")
            yield {"type": "error", "data": f"An error occurred: {e}"}