import streamlit as st
import os
import time
from dotenv import load_dotenv

load_dotenv()
os.environ["USER_AGENT"] = "Raushan_RAG_App/1.0"

from langchain_groq import ChatGroq
from langchain_community.document_loaders import WebBaseLoader
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_community.vectorstores import FAISS

# ✅ LangSmith Tracking
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "Rag_Groq"
os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGSMITH_API_KEY")

# API Key
groq_api_key = os.getenv("GROQ_API_KEY")

# ✅ Build vector store once
if "vector" not in st.session_state:

    st.session_state.embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )

    loader = WebBaseLoader(
        "https://en.wikipedia.org/wiki/Artificial_intelligence"
    )
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    split_docs = text_splitter.split_documents(docs)

    st.session_state.vector = FAISS.from_documents(
        split_docs,
        st.session_state.embeddings
    )

st.title("RAG with Groq API and Ollama Embeddings")

# ✅ LLM
llm = ChatGroq(
    groq_api_key=groq_api_key,
    model_name="llama-3.1-8b-instant"
)

# ✅ Prompt
prompt = ChatPromptTemplate.from_template(
    """Answer the question based on the following context:

    <context>
    {context}
    </context>

    Question: {input}
    """
)

# Chains
document_chain = create_stuff_documents_chain(llm, prompt)

retriever = st.session_state.vector.as_retriever()
retrieval_chain = create_retrieval_chain(retriever, document_chain)

# UI
user_prompt = st.text_input("Enter your question here")

if user_prompt:
    start = time.process_time()

    # ✅ LangSmith metadata + tracing config
    response = retrieval_chain.invoke(
        {"input": user_prompt},
        config={
            "metadata": {
                "app": "streamlit-rag",
                "llm": "groq",
                "embedding": "ollama"
            }
        }
    )

    st.write("Response time:", time.process_time() - start)
    st.write(response["answer"])

    with st.expander("Document Similarity Search"):
        for i, doc in enumerate(response["context"]):
            st.write(doc.page_content)
            st.write("--------------")
