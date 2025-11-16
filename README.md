# AmbedkarGPT-Intern-Task

A small, local command-line Python RAG (Retrieval-Augmented Generation) prototype that enables Q&A over a text excerpt from Dr. B.R. Ambedkar's speech. This project uses LangChain for orchestration, ChromaDB as a local vector store, HuggingFace embeddings, and Ollama for local LLM inference.

## Prerequisites

- **Python 3.8+**
- **Ollama** installed and running locally

## Setup Instructions

### 1. Install Ollama

Install Ollama on your system:

```bash
curl -fsSL https://ollama.ai/install.sh | sh
```

Pull the Mistral model:

```bash
ollama pull mistral
```

### 2. Create Virtual Environment

```bash
# Create virtual environment
python -m venv ambedkar-gpt-env

# Activate virtual environment
# On Windows:
ambedkar-gpt-env\Scripts\activate
# On macOS/Linux:
source ambedkar-gpt-env/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Usage

### First Time Setup - Build the Vector Index

Before using the Q&A system, you need to build the vector index from the speech text:

```bash
python main.py --rebuild
```

Expected output:
```
[INFO] Loading speech.txt...
[INFO] Splitting into 4 chunks...
[INFO] Creating embeddings and persisting Chroma DB...
[INFO] ChromaDB created and persisted successfully!
[INFO] Done. Run `python main.py` to start Q&A.
```

### Start Q&A Session

```bash
python main.py
```

Example interaction:
```
AmbedkarGPT Ready! Ask questions about the speech. Type 'quit' to exit.

AmbedkarGPT> Why is the belief in shastras a problem?

[Thinking...]
According to the text, the belief in the sanctity of the shastras is problematic because it perpetuates the caste system. The author argues that as long as people believe in the shastras as sacred and infallible, they will never be able to get rid of caste...

Source chunks:
- chunk_1: The real remedy is to destroy the belief in the sanctity of the shastras. How do you expect to succeed if you allow the shastras to continue to be held as sacred and infallible...
```

### Commands

- **Start Q&A**: `python main.py`
- **Rebuild index**: `python main.py --rebuild`
- **Quit Q&A**: Type `quit`, `exit`, or `q` in the interactive session, or press `Ctrl+C`

## Project Structure

```
AmbedkarGPT-Intern-Task/
├── main.py              # Main application with RAG pipeline
├── requirements.txt     # Python dependencies
├── speech.txt          # Source text for Q&A
├── README.md           # This file
└── chroma_db/          # ChromaDB vector store (created after --rebuild)
```

## Features

- **Local-only**: No API keys or external accounts required
- **Persistent storage**: ChromaDB is saved to disk and reused between sessions
- **Context-aware answers**: Responses are based only on the provided speech text
- **Source tracking**: Shows which text chunks were used to generate each answer
- **Interactive REPL**: Easy-to-use command-line interface

## Technical Details

- **Text splitting**: Uses CharacterTextSplitter with 500 character chunks and 50 character overlap
- **Embeddings**: HuggingFace `sentence-transformers/all-MiniLM-L6-v2` model
- **Vector store**: ChromaDB with local persistence to `./chroma_db`
- **LLM**: Ollama running Mistral model locally
- **Retrieval**: Top-k similarity search (k=3) for context retrieval

## Troubleshooting

### Reset ChromaDB
If you need to reset the vector database:
```bash
python main.py --rebuild
```

### Ollama Issues
- Ensure Ollama is running: `ollama serve`
- Verify Mistral model is available: `ollama list`
- Re-pull the model if needed: `ollama pull mistral`

### Python Environment Issues
- Ensure you're using the correct virtual environment
- Reinstall requirements if needed: `pip install -r requirements.txt --force-reinstall`

## Notes

- This is a demo project designed for local development and testing
- The system only answers based on the provided speech text, not general knowledge
- All processing happens locally - no data is sent to external services