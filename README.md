# 📖 StudyDoc — Your Personal AI Reading Companion

StudyDoc is a professional, high-performance local document Q&A assistant. It enables users to upload multiple PDF documents, automatically ingest and index them into a local vector database, and chat with their documents using state-of-the-art semantic search and Retrieval-Augmented Generation (RAG). 

Featuring a premium, custom-styled dark interface with futuristic glow effects, StudyDoc is designed to make reading, researching, and extracting information from documents fast, precise, and visually stunning.

---

##  Key Features

* **Multi-PDF Library Ingestion**: Upload and index multiple PDF files simultaneously.
* **Semantic Search & Retrieval**: Powered by `ChromaDB` and HuggingFace's `all-mpnet-base-v2` embedding model.
* **Maximal Marginal Relevance (MMR)**: Advanced retrieval controls to balance relevance and diversity of context passages.
* **Mistral AI Integration**: Leverages Mistral AI (`mistral-small-2603`) for highly accurate, contextual answers.
* **Contextual Citations**: Every answer highlights the source document and specific page numbers it retrieved the answer from.
* **Premium Dark UI**: Styled using custom CSS, featuring modern typography (Geist and Geist Pixel fonts), sleek card interfaces, and interactive status indicators.

---

##  Technology Stack

* **Frontend Framework**: [Streamlit](https://streamlit.io/) with custom HTML/CSS injections for a premium user experience.
* **LLM Orchestration**: [LangChain](https://www.langchain.com/) (including `langchain-community`, `langchain-chroma`, and `langchain-mistralai`).
* **Vector Store**: [ChromaDB](https://www.trychroma.com/) for local vector indexing and retrieval.
* **Embeddings**: Hugging Face's `sentence-transformers/all-mpnet-base-v2` for generating dense vector representations.
* **Language Model**: [Mistral AI API](https://mistral.ai/) (`mistral-small-2603`).
* **Document Parsing**: `PyPDF` / `PyPDFLoader` for extracting text and metadata from PDF files.

---

##  Installation & Setup

Follow these steps to run StudyDoc locally on your machine:

### 1. Prerequisites
Ensure you have the following installed:
* **Python 3.9** or higher.
* A **Mistral AI API Key** (Get one from [Mistral Console](https://console.mistral.ai/)).

### 2. Clone the Repository
Clone this repository to your local system:
```bash
git clone https://github.com/YOUR_USERNAME/StudyDoc.git
cd StudyDoc
```

### 3. Create a Virtual Environment
It is highly recommended to use a virtual environment:
```bash
# On Windows
python -m venv venv
venv\Scripts\activate

# On macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies
Install all required libraries using `pip`:
```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables
Create a file named `.env` in the root directory of the project and add your Mistral AI API key:
```env
MISTRAL_API_KEY=your_mistral_api_key_here
```

---

##  How to Run

Launch the Streamlit server from your terminal:
```bash
streamlit run app.py
```

Once started, the application will automatically open in your default web browser at `http://localhost:8501`.

---

##  How to Use

1. **Upload Documents**: Use the file uploader in the sidebar to upload one or more PDFs.
2. **Build Library**: Click **"Build library"** to parse, chunk, embed, and store your documents. (The first run may take a moment as the HuggingFace embedding model is downloaded locally).
3. **Adjust Retrieval Settings** (Optional):
   * **Passages to retrieve (k)**: The number of text passages to send to the LLM.
   * **Candidate pool (fetch_k)**: The initial pool of documents retrieved before applying diversity selection.
   * **Diversity (λ, MMR)**: Balance parameter for Maximal Marginal Relevance. Lower values increase diversity; higher values focus on strict relevance.
4. **Chat**: Type a question in the chat input. The assistant will retrieve relevant context, formulate an answer, and list the exact source citations (e.g. `document.pdf · p.4`) at the bottom of its response.
5. **Reset**: Use the **"Clear conversation"** button in the sidebar to reset the chat.

---

##  Project Structure

```text
StudyDoc/
├── app.py                  # Main Streamlit application and layout
├── requirements.txt        # Python dependency list
├── .env                    # Environment configuration (API keys)
└── README.md               # Project documentation
```

---

## 📄 License
This project is licensed under the [MIT License](LICENSE).
