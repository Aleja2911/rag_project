import streamlit as st
import os
from dotenv import load_dotenv
from pypdf import PdfReader
from llama_index.core.schema import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import VectorStoreIndex
from llama_index.llms.groq import Groq
from llama_index.core.chat_engine import ContextChatEngine
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.base.llms.types import ChatMessage, MessageRole
import requests
from bs4 import BeautifulSoup

# 🔐 Load API keys
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))
groq_key = os.getenv("GROQ_API_KEY")
hf_token = os.getenv("HF_TOKEN")

# 📄 Load PDFs
def load_pdfs():
    pdf_folder = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(pdf_folder, exist_ok=True)
    docs = []
    for filename in os.listdir(pdf_folder):
        if filename.endswith(".pdf"):
            path = os.path.join(pdf_folder, filename)
            reader = PdfReader(path)
            full_text = ""
            for page in reader.pages:
                full_text += (page.extract_text() or "") + "\n"
            docs.append(Document(text=full_text, metadata={"file_name": filename}))
    return docs

# 🌐 Load websites
def load_websites(urls):
    docs = []
    for url in urls:
        try:
            response = requests.get(url)
            soup = BeautifulSoup(response.text, "html.parser")
            text = soup.get_text(separator="\n", strip=True)
            docs.append(Document(text=text, metadata={"source": url}))
        except Exception as e:
            st.warning(f"⚠️ Error loading {url}: {e}")
    return docs

# 🧠 Build index
def build_index(documents):
    splitter = SentenceSplitter(chunk_size=800, chunk_overlap=150)
    nodes = splitter.get_nodes_from_documents(documents)
    embeddings = HuggingFaceEmbedding(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        cache_folder=os.path.join(os.path.dirname(__file__), "embedding_model")
    )
    index = VectorStoreIndex(nodes, embed_model=embeddings)
    return index

# 💬 Setup bot with memory
@st.cache_resource
def init_bot():
    pdf_docs = load_pdfs()
    web_docs = load_websites([
        "https://www.apotheken-umschau.de/medikamente/beipackzettel/ibuprofen-al-400-filmtabletten-3530945.html"
    ])
    all_docs = pdf_docs + web_docs
    index = build_index(all_docs)

    llm = Groq(model="llama-3.3-70b-versatile", token=groq_key)
    retriever = index.as_retriever(similarity_top_k=3)
    memory = ChatMemoryBuffer.from_defaults()
    prefix_messages = [
        ChatMessage(role=MessageRole.SYSTEM, content="You are a helpful medical assistant."),
        ChatMessage(role=MessageRole.SYSTEM, content="Answer only from retrieved context and previous conversation."),
        ChatMessage(role=MessageRole.SYSTEM, content="Keep your answers short and succinct.")
    ]
    chat_engine = ContextChatEngine(
        llm=llm, retriever=retriever, memory=memory, prefix_messages=prefix_messages
    )
    return chat_engine, index

# 🖥️ Streamlit UI
st.set_page_config(page_title="Symptom Chat", layout="centered")
st.title("💬 Symptom Chat")
st.markdown("Tell me about your symptoms. Do you want medication or natural remedies suggestions? For adult or kid? Type **'end'** to end the conversation.")

# 🧠 Initialize session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "chat_engine" not in st.session_state:
    st.session_state.chat_engine, st.session_state.index = init_bot()

# 💬 Chat input
user_input = st.chat_input("Type your question here...")

if user_input:
    if user_input.strip().lower() == "end":
        st.markdown("👋 Conversation ended. Thank you for your questions. Get well soon!")
        st.session_state.chat_history.clear()
        st.stop()

    response = st.session_state.chat_engine.chat(user_input)
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    st.session_state.chat_history.append({"role": "assistant", "content": response.response})

# 🔁 Display chat history
for msg in st.session_state.chat_history:
    st.chat_message(msg["role"]).markdown(msg["content"])

    st.markdown("⚠️ *Disclaimer: No liability or warranty. Always consult qualified professionals.*")