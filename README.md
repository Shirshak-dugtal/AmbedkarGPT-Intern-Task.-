# AmbedkarGPT-Intern-Task

A local Python RAG (Retrieval-Augmented Generation) system that enables Q&A over Dr. B.R. Ambedkar's speech about the shastras and caste system. Built with LangChain, ChromaDB, HuggingFace embeddings, and Ollama for completely local AI processing.

## Features

- 🤖 **Local AI Processing** - No API keys or internet required
- 🌐 **Dual Interface** - Command-line and web-based interfaces
- 📚 **RAG Pipeline** - Retrieval-augmented generation for accurate answers
- 💾 **Persistent Storage** - ChromaDB saves embeddings for fast startup
- 🔍 **Source Tracking** - Shows which text chunks were used for each answer
- 🎯 **Context-Only Answers** - Responses based strictly on provided text

## Quick Start

### Prerequisites
- Python 3.8+
- Ollama installed locally

### Installation

1. **Install and setup Ollama:**
   ```bash
   curl -fsSL https://ollama.ai/install.sh | sh
   ollama pull mistral
   ollama serve  # Keep this running
   ```

2. **Setup the project:**
   ```bash
   # Clone or download this project
   cd AmbedkarGPT-Intern-Task
   
   # Create virtual environment
   python -m venv .venv
   
   # Activate virtual environment
   .venv\Scripts\activate  # Windows
   # source .venv/bin/activate  # macOS/Linux
   
   # Install dependencies
   pip install -r requirements.txt
   ```

3. **Build the knowledge base (one-time setup):**
   ```bash
   python main.py --rebuild
   ```

## Usage

### Command-Line Interface
```bash
python main.py
```

### Web Interface 
```bash
streamlit run streamlit_app.py
```
Opens at http://localhost:8501 with an interactive web UI.

### Example Usage
```
AmbedkarGPT> Why is the belief in shastras a problem?

According to the text, the belief in the sanctity of the shastras 
is problematic because it perpetuates the caste system...

Source chunks:
- chunk_1: The real remedy is to destroy the belief in the sanctity...
```

## Project Structure

```
AmbedkarGPT-Intern-Task/
├── main.py                      # CLI application
├── streamlit_app.py            # Web interface
├── speech.txt                  # Source document
├── requirements.txt            # Dependencies
├── README.md                   # This file
├── TECHNICAL_DOCUMENTATION.md  # Detailed technical docs
└── chroma_db/                 # Vector database (auto-generated)
```

## Technology Stack

- **LangChain** - RAG framework and orchestration
- **ChromaDB** - Vector database for semantic search
- **Sentence Transformers** - Text embeddings (all-MiniLM-L6-v2)
- **Ollama + Mistral** - Local language model (7B parameters)
- **Streamlit** - Web interface

## Commands

| Command | Purpose |
|---------|---------|
| `python main.py` | Start CLI interface |
| `python main.py --rebuild` | Rebuild vector index |
| `streamlit run streamlit_app.py` | Start web interface |

## Troubleshooting

**Ollama connection error?**
```bash
ollama serve  # Make sure Ollama is running
ollama list   # Check if mistral model is available
```

**ChromaDB not found?**
```bash
python main.py --rebuild  # Rebuild the vector index
```

**Need to reset everything?**
```bash
# Delete the vector database and rebuild
rm -rf chroma_db/
python main.py --rebuild
```

## Sample Questions

- "Why is the belief in shastras a problem?"
- "What is the real remedy according to the text?"
- "How does the author compare social reform to gardening?"
- "What is the real enemy mentioned in the speech?"

## Documentation

For detailed technical documentation, architecture explanations, and implementation details, see [TECHNICAL_DOCUMENTATION.md](TECHNICAL_DOCUMENTATION.md).

## License

Open source - feel free to use and modify!