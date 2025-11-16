#!/usr/bin/env python3
"""
AmbedkarGPT-Intern-Task: A local Python RAG prototype
Uses LangChain, ChromaDB, HuggingFace embeddings, and Ollama
"""

import argparse
import os
import sys
from typing import List

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


class AmbedkarGPT:
    def __init__(self):
        self.persist_directory = "./chroma_db"
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.llm = Ollama(model="mistral")
        self.vectorstore = None
        self.rag_chain = None

    def load_and_split_documents(self) -> List:
        """Load speech.txt and split into chunks"""
        print("[INFO] Loading speech.txt...")
        
        if not os.path.exists("speech.txt"):
            print("[ERROR] speech.txt not found in current directory!")
            sys.exit(1)
        
        loader = TextLoader("speech.txt")
        documents = loader.load()
        
        text_splitter = CharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separator=" "
        )
        
        chunks = text_splitter.split_documents(documents)
        print(f"[INFO] Splitting into {len(chunks)} chunks...")
        
        return chunks

    def build_vectorstore(self, documents: List):
        """Create embeddings and persist Chroma DB"""
        print("[INFO] Creating embeddings and persisting Chroma DB...")
        
        # Remove existing chroma db if it exists
        if os.path.exists(self.persist_directory):
            import shutil
            shutil.rmtree(self.persist_directory)
        
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        
        self.vectorstore.persist()
        print("[INFO] ChromaDB created and persisted successfully!")

    def load_existing_vectorstore(self):
        """Load existing ChromaDB from disk"""
        if not os.path.exists(self.persist_directory):
            print("[ERROR] ChromaDB not found. Run with --rebuild to create it.")
            sys.exit(1)
        
        print("[INFO] Loading existing ChromaDB...")
        self.vectorstore = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings
        )

    def setup_rag_chain(self):
        """Setup the RAG chain using LCEL"""
        if self.vectorstore is None:
            print("[ERROR] Vectorstore not initialized!")
            sys.exit(1)
        
        retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3}
        )
        
        prompt_template = """You are an AI assistant that answers questions based only on the provided context. 
        Do not use any external knowledge. If you cannot answer based on the context, say so.

        Context: {context}

        Question: {question}

        Answer based only on the provided context:"""
        
        prompt = PromptTemplate.from_template(prompt_template)
        
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)
        
        self.rag_chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        self.retriever = retriever

    def rebuild_index(self):
        """Rebuild the vector index from scratch"""
        documents = self.load_and_split_documents()
        self.build_vectorstore(documents)
        print("[INFO] Done. Run `python main.py` to start Q&A.")

    def run_repl(self):
        """Run the interactive Q&A loop"""
        self.load_existing_vectorstore()
        self.setup_rag_chain()
        
        print("\nAmbedkarGPT Ready! Ask questions about the speech. Type 'quit' to exit.\n")
        
        while True:
            try:
                question = input("AmbedkarGPT> ").strip()
                
                if question.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break
                
                if not question:
                    continue
                
                print("\n[Thinking...]")
                
                # Get the answer
                answer = self.rag_chain.invoke(question)
                
                # Get source documents
                source_docs = self.retriever.invoke(question)
                
                print(f"\n{answer}")
                
                # Show source chunks
                if source_docs:
                    print("\nSource chunks:")
                    for i, doc in enumerate(source_docs):
                        content_preview = doc.page_content[:200]
                        if len(doc.page_content) > 200:
                            content_preview += "..."
                        print(f"- chunk_{i+1}: {content_preview}")
                
                print()  # Empty line for readability
                
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"\n[ERROR] {str(e)}")


def main():
    parser = argparse.ArgumentParser(description="AmbedkarGPT - Local RAG Prototype")
    parser.add_argument(
        "--rebuild", 
        action="store_true", 
        help="Rebuild the vector index from speech.txt"
    )
    
    args = parser.parse_args()
    
    app = AmbedkarGPT()
    
    if args.rebuild:
        app.rebuild_index()
    else:
        app.run_repl()


if __name__ == "__main__":
    main()