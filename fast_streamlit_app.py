#!/usr/bin/env python3
"""
AmbedkarGPT Fast Startup - Streamlit Interface
Optimized version with faster loading
"""

import streamlit as st
import os
import sys
from typing import List

# Only import heavy libraries when needed
def load_heavy_imports():
    from langchain_community.document_loaders import TextLoader
    from langchain_text_splitters import CharacterTextSplitter
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import Chroma
    from langchain_community.llms import Ollama
    from langchain_core.prompts import PromptTemplate
    from langchain_core.runnables import RunnablePassthrough
    from langchain_core.output_parsers import StrOutputParser
    return (TextLoader, CharacterTextSplitter, HuggingFaceEmbeddings, 
            Chroma, Ollama, PromptTemplate, RunnablePassthrough, StrOutputParser)


class FastAmbedkarGPT:
    def __init__(self):
        self.persist_directory = "./chroma_db"
        self.embeddings = None
        self.llm = None
        self.vectorstore = None
        self.rag_chain = None
        self.retriever = None
        self._imports_loaded = False

    def ensure_imports(self):
        """Load heavy imports only when needed"""
        if not self._imports_loaded:
            global TextLoader, CharacterTextSplitter, HuggingFaceEmbeddings
            global Chroma, Ollama, PromptTemplate, RunnablePassthrough, StrOutputParser
            
            (TextLoader, CharacterTextSplitter, HuggingFaceEmbeddings, 
             Chroma, Ollama, PromptTemplate, RunnablePassthrough, StrOutputParser) = load_heavy_imports()
            self._imports_loaded = True

    @st.cache_resource
    def get_embeddings(_self):
        """Get embeddings model with caching"""
        _self.ensure_imports()
        return HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

    @st.cache_resource
    def get_llm(_self):
        """Get LLM with caching"""
        _self.ensure_imports()
        return Ollama(model="mistral")

    def load_vectorstore(self):
        """Load existing ChromaDB from disk"""
        self.ensure_imports()
        
        if not os.path.exists(self.persist_directory):
            st.error("❌ ChromaDB not found!")
            st.info("💡 Run `python main.py --rebuild` to create the index")
            st.stop()
        
        if self.embeddings is None:
            self.embeddings = self.get_embeddings()
        
        self.vectorstore = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings
        )

    def setup_rag_chain(self):
        """Setup the RAG chain"""
        self.ensure_imports()
        
        if self.llm is None:
            self.llm = self.get_llm()
        
        if self.vectorstore is None:
            self.load_vectorstore()
        
        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3}
        )
        
        prompt_template = """Answer using ONLY the provided CONTEXT. If the answer isn't in the context, say "I don't know based on the provided text."

CONTEXT: {context}
QUESTION: {question}
ANSWER:"""
        
        prompt = PromptTemplate.from_template(prompt_template)
        
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)
        
        self.rag_chain = (
            {"context": self.retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )

    def get_answer(self, question):
        """Get answer for a question"""
        try:
            if self.rag_chain is None:
                self.setup_rag_chain()
            
            answer = self.rag_chain.invoke(question)
            source_docs = self.retriever.invoke(question)
            return answer, source_docs
        except Exception as e:
            return f"Error: {str(e)}", []


def main():
    st.set_page_config(
        page_title="AmbedkarGPT - Fast",
        page_icon="⚡",
        layout="wide"
    )
    
    st.title("⚡ AmbedkarGPT - Fast Edition")
    st.markdown("*Optimized for quick startup - Ask questions about Dr. B.R. Ambedkar's speech*")
    
    # Initialize with minimal loading
    if 'fast_app' not in st.session_state:
        st.session_state.fast_app = FastAmbedkarGPT()
        st.session_state.system_ready = False
    
    # Sidebar
    with st.sidebar:
        st.header("⚡ Fast Mode")
        st.info("Models load only when you ask your first question")
        
        if st.button("🔄 Reset System"):
            st.session_state.fast_app = FastAmbedkarGPT()
            st.session_state.system_ready = False
            st.rerun()
        
        st.header("💡 Try These Questions")
        examples = [
            "Why is belief in shastras problematic?",
            "What is the real remedy?",
            "How is social reform like gardening?"
        ]
        
        for i, ex in enumerate(examples):
            if st.button(ex, key=f"fast_ex_{i}", use_container_width=True):
                st.session_state.current_question = ex
    
    # Main interface
    question = st.text_input(
        "Ask your question:",
        value=st.session_state.get('current_question', ''),
        placeholder="e.g., Why is the belief in shastras a problem?",
        key="main_question_input"
    )
    
    ask_clicked = st.button("🔍 Ask", type="primary", key="main_ask_button")
    
    if ask_clicked:
        if question.strip():
            # Initialize system on first use
            if not st.session_state.system_ready:
                progress = st.progress(0)
                status = st.empty()
                
                try:
                    status.text("🔧 Loading AI models...")
                    progress.progress(25)
                    
                    status.text("📚 Loading knowledge base...")
                    st.session_state.fast_app.load_vectorstore()
                    progress.progress(75)
                    
                    status.text("⚡ Ready!")
                    progress.progress(100)
                    st.session_state.system_ready = True
                    
                    # Clear progress indicators
                    progress.empty()
                    status.empty()
                    
                except Exception as e:
                    st.error(f"❌ Startup failed: {str(e)}")
                    return
            
            # Get answer
            with st.spinner("🤔 Thinking..."):
                answer, source_docs = st.session_state.fast_app.get_answer(question.strip())
            
            # Display results
            st.markdown("### 💭 Answer")
            st.markdown(f"**{answer}**")
            
            if source_docs:
                st.markdown("### 📄 Sources")
                for i, doc in enumerate(source_docs, 1):
                    with st.expander(f"Source {i}"):
                        st.text(doc.page_content)
            
            # Clear session question
            if 'current_question' in st.session_state:
                del st.session_state.current_question
        else:
            st.warning("⚠️ Please enter a question first.")


if __name__ == "__main__":
    main()