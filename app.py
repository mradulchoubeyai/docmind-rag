import streamlit as st
import os
import tempfile
from operator import itemgetter
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, UnstructuredPowerPointLoader, WebBaseLoader, YoutubeLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
import time

# ============================================
# PAGE CONFIG (Must be the first Streamlit command)
# ============================================
st.set_page_config(
    page_title="DocMind - AI Document Chat",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# INITIALIZE SESSION STATE (BULLETPROOF)
# ============================================
if "messages" not in st.session_state:
    st.session_state.messages = []
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None
if "ready" not in st.session_state:
    st.session_state.ready = False
if "source_docs" not in st.session_state:
    st.session_state.source_docs = []
if "processed_file_name" not in st.session_state:
    st.session_state.processed_file_name = None

# ============================================
# SECRETS - READ API KEY FROM STREAMLIT CLOUD
# ============================================
try:
    GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
except KeyError:
    st.error("Groq API key not found. Please set it in Streamlit secrets.")
    st.stop()

# ============================================
# CREATE VECTOR STORE FUNCTION (UPDATED DEFAULT MODEL)
# ============================================
def create_vector_store(documents, model_name="llama-3.3-70b-versatile", temperature=0.2):
    """Create vector store and RAG chain from documents"""
    # Chunking
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    docs = text_splitter.split_documents(documents)
    
    # Embeddings (local - lightweight model)
    with st.spinner("🔢 Generating embeddings..."):
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
    
    # FAISS Vector Store
    vectorstore = FAISS.from_documents(docs, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    
    # Groq LLM
    os.environ["GROQ_API_KEY"] = GROQ_API_KEY
    llm = ChatGroq(
        model_name=model_name,
        temperature=temperature
    )
    
    # Prompt Template
    prompt = ChatPromptTemplate.from_template("""
    You are DocMind, an AI assistant specialized in answering questions based on documents.
    
    **Guidelines:**
    1. Answer based ONLY on the provided context.
    2. If the context doesn't contain the answer, say: "I don't have enough information in the document."
    3. Cite sources by referencing specific parts of the context.
    4. Be concise but thorough.
    
    **Context:**
    {context}
    
    **Conversation History:**
    {history}
    
    **Question:** {input}
    """)
    
    # LCEL Chain
    def format_docs(docs):
        st.session_state.source_docs = docs
        return "\n\n".join(doc.page_content for doc in docs)
    
    def get_history(input_dict):
        messages = st.session_state.get("messages", [])
        history = messages[-5:] if messages else []
        history_str = "\n".join([f"{m['role']}: {m['content']}" for m in history])
        return history_str
    
    rag_chain = (
        {
            "context": itemgetter("input") | retriever | RunnableLambda(format_docs),
            "history": RunnableLambda(get_history),
            "input": itemgetter("input")
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    st.session_state.rag_chain = rag_chain
    st.session_state.ready = True
    st.session_state.messages = []

# ============================================
# SIDEBAR - CONFIGURATION
# ============================================
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/chat.png", width=80)
    st.title("🧠 DocMind")
    st.caption("AI-Powered Document Intelligence")
    
    st.divider()
    
    # Model Selection (Updated default index)
    st.subheader("⚙️ Model Settings")
    model_options = ["gemma2-9b-it", "llama-3.3-70b-versatile", "mixtral-8x7b-32768"]
    selected_model = st.selectbox("Select LLM", model_options, index=1)  # Default to llama-3.3-70b-versatile
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.1)
    
    st.divider()
    
    # Data Source Type
    st.subheader("📂 Data Source")
    source_type = st.radio(
        "Select input type:",
        ["📄 Upload File", "🌐 URL / Webpage", "▶️ YouTube Video"]
    )
    
    # --- File Uploader ---
    if source_type == "📄 Upload File":
        uploaded_file = st.file_uploader(
            "Upload PDF, DOCX, or PPTX",
            type=["pdf", "docx", "pptx"]
        )
        process_btn = st.button("🚀 Process Document", use_container_width=True)
        
        if process_btn and uploaded_file:
            with st.spinner(f"📖 Processing {uploaded_file.name}..."):
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
                        tmp.write(uploaded_file.getbuffer())
                        tmp_path = tmp.name
                    
                    file_ext = os.path.splitext(uploaded_file.name)[1].lower()
                    if file_ext == ".pdf":
                        loader = PyPDFLoader(tmp_path)
                    elif file_ext == ".docx":
                        loader = Docx2txtLoader(tmp_path)
                    elif file_ext == ".pptx":
                        loader = UnstructuredPowerPointLoader(tmp_path)
                    else:
                        st.error("Unsupported format")
                        st.stop()
                    
                    documents = loader.load()
                    st.session_state.processed_file_name = uploaded_file.name
                    
                    create_vector_store(documents, selected_model, temperature)
                    
                    os.unlink(tmp_path)
                    st.success(f"✅ Processed: {uploaded_file.name}")
                    st.balloons()
                    
                except Exception as e:
                    st.error(f"❌ Error: {e}")
    
    # --- URL / Webpage ---
    elif source_type == "🌐 URL / Webpage":
        url_input = st.text_input("Enter URL:", placeholder="https://example.com/article")
        process_btn = st.button("🚀 Fetch & Process", use_container_width=True)
        
        if process_btn and url_input:
            with st.spinner(f"📡 Fetching {url_input}..."):
                try:
                    loader = WebBaseLoader(url_input)
                    documents = loader.load()
                    st.session_state.processed_file_name = url_input
                    
                    create_vector_store(documents, selected_model, temperature)
                    st.success(f"✅ Fetched: {url_input}")
                    st.balloons()
                    
                except Exception as e:
                    st.error(f"❌ Error: {e}")
    
    # --- YouTube ---
    elif source_type == "▶️ YouTube Video":
        yt_input = st.text_input("Enter YouTube URL:", placeholder="https://youtube.com/watch?v=...")
        process_btn = st.button("🚀 Fetch Transcript", use_container_width=True)
        
        if process_btn and yt_input:
            with st.spinner(f"📺 Fetching transcript..."):
                try:
                    loader = YoutubeLoader.from_youtube_url(yt_input, add_video_info=True)
                    documents = loader.load()
                    st.session_state.processed_file_name = "YouTube: " + documents[0].metadata.get("title", "Video")
                    
                    create_vector_store(documents, selected_model, temperature)
                    st.success(f"✅ Fetched: {st.session_state.processed_file_name}")
                    st.balloons()
                    
                except Exception as e:
                    st.error(f"❌ Error: {e}")
    
    st.divider()
    
    # Clear Chat Button
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.source_docs = []
        st.rerun()
    
    # Status Indicator
    if st.session_state.ready:
        st.success("✅ Ready to chat!")
    else:
        st.info("📌 Process a document to start")

# ============================================
# MAIN CHAT INTERFACE
# ============================================
st.markdown("""
<style>
    .stChatMessage { padding: 10px 15px; border-radius: 10px; margin: 5px 0; }
    .user-message { background: linear-gradient(135deg, #6C63FF, #4A42DB); color: white; border-radius: 15px 15px 5px 15px; padding: 12px 18px; max-width: 80%; margin-left: auto; }
    .assistant-message { background: #2D2D44; color: #E0E0E0; border-radius: 15px 15px 15px 5px; padding: 12px 18px; max-width: 80%; margin-right: auto; }
    .stChatInput { border-radius: 25px !important; }
    .css-1y4p8pa { max-width: 100% !important; }
    .source-badge { background: #1E1E2E; padding: 5px 10px; border-radius: 20px; font-size: 12px; color: #888; border: 1px solid #333; display: inline-block; margin: 5px 0; }
</style>
""", unsafe_allow_html=True)

# Header
col1, col2 = st.columns([1, 5])
with col1:
    st.markdown("🧠")
with col2:
    st.markdown("### DocMind – AI Document Intelligence")
    if st.session_state.processed_file_name:
        st.caption(f"📄 Active: `{st.session_state.processed_file_name}`")

st.divider()

# Chat History
chat_container = st.container()
with chat_container:
    messages = st.session_state.get("messages", [])
    if not messages:
        st.info("💡 **Welcome to DocMind!** Process a document from the sidebar and start asking questions.")
    else:
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            avatar = "🧑‍💻" if role == "user" else "🧠"
            
            with st.chat_message(role, avatar=avatar):
                st.write(content)
                
                if role == "assistant" and "sources" in msg:
                    with st.expander("📚 View Source Chunks", expanded=False):
                        for i, doc in enumerate(msg["sources"]):
                            st.markdown(f"**Chunk {i+1}:**")
                            st.text(doc.page_content[:400] + "..." if len(doc.page_content) > 400 else doc.page_content)
                            st.divider()

# Chat Input
if st.session_state.ready:
    if prompt := st.chat_input("💬 Ask about your document..."):
        st.chat_message("user", avatar="🧑‍💻").write(prompt)
        messages = st.session_state.get("messages", [])
        messages.append({"role": "user", "content": prompt})
        st.session_state.messages = messages
        
        with st.chat_message("assistant", avatar="🧠"):
            with st.spinner("🧠 Thinking..."):
                try:
                    chain = st.session_state.rag_chain
                    if chain is not None:
                        st.session_state.source_docs = []
                        response = chain.invoke({"input": prompt})
                        sources = st.session_state.source_docs if st.session_state.source_docs else []
                        
                        st.write(response)
                        
                        if sources:
                            with st.expander("📚 View Source Chunks", expanded=False):
                                for i, doc in enumerate(sources[:4]):
                                    st.markdown(f"**Chunk {i+1}:**")
                                    st.text(doc.page_content[:400] + "..." if len(doc.page_content) > 400 else doc.page_content)
                                    st.divider()
                        
                        messages = st.session_state.get("messages", [])
                        messages.append({
                            "role": "assistant",
                            "content": response,
                            "sources": sources
                        })
                        st.session_state.messages = messages
                    else:
                        st.error("Please process a document first!")
                except Exception as e:
                    st.error(f"❌ Error: {e}")
else:
    st.info("👈 Please process a document from the sidebar to begin chatting.")

st.divider()
st.caption("🔒 Powered by Groq Cloud | Embeddings: all-MiniLM-L6-v2 | Vector DB: FAISS")