import streamlit as st
import os
import tempfile
from operator import itemgetter
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, UnstructuredPowerPointLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage

# =============================================
# 🔑 PASTE YOUR GROQ API KEY HERE
# =============================================
GROQ_API_KEY = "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"   # <--- CHANGE THIS
# =============================================

MODEL_NAME = "llama-3.3-70b-versatile"  # Change to active model if needed

# --- Session State ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "llm" not in st.session_state:
    st.session_state.llm = None
if "ready" not in st.session_state:
    st.session_state.ready = False

st.set_page_config(page_title="Chat with your Docs (RAG + Groq)", layout="wide")
st.title("💬 Chat with your Documents (PDF, DOCX, PPTX)")

with st.sidebar:
    st.header("⚙️ Configuration")
    
    if st.button("🔍 Check Active Models"):
        try:
            import groq
            client = groq.Groq(api_key=GROQ_API_KEY)
            models = client.models.list()
            active = [m.id for m in models.data if getattr(m, 'active', False)]
            if active:
                st.success("✅ Active models:")
                for m in active:
                    st.code(m)
            else:
                st.error("No active models found.")
        except Exception as e:
            st.error(f"Error: {e}")

    st.info(f"🧠 Using model: **{MODEL_NAME}**")
    
    uploaded_file = st.file_uploader(
        "Upload your document (PDF, DOCX, PPTX)",
        type=["pdf", "docx", "pptx"]
    )
    
    if st.button("🚀 Process Document"):
        if not GROQ_API_KEY or GROQ_API_KEY == "YOUR_GROQ_API_KEY_HERE":
            st.error("Please paste your actual Groq API key in the code!")
        elif uploaded_file is not None:
            with st.spinner("Processing document... (this may take 30-60 seconds)"):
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
                        st.error("Unsupported file type")
                        st.stop()
                    
                    documents = loader.load()
                    
                    # --- FIX 1: LARGER CHUNKS (Better context capture) ---
                    text_splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1000,    # Larger = more context per chunk
                        chunk_overlap=200   # Overlap prevents context loss
                    )
                    docs = text_splitter.split_documents(documents)
                    
                    if not docs:
                        st.error("No text could be extracted from this document. Is it scanned or image-based?")
                        st.stop()
                    
                    # Embeddings
                    embeddings = HuggingFaceEmbeddings(
                        model_name="sentence-transformers/all-MiniLM-L6-v2"
                    )
                    
                    # --- FIX 2: INCREASE k TO 5 (More chances to find relevant text) ---
                    vectorstore = FAISS.from_documents(docs, embeddings)
                    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
                    
                    os.environ["GROQ_API_KEY"] = GROQ_API_KEY
                    llm = ChatGroq(
                        model_name=MODEL_NAME,
                        temperature=0.2
                    )
                    
                    st.session_state.retriever = retriever
                    st.session_state.llm = llm
                    st.session_state.ready = True
                    st.session_state.messages = []  # Reset chat
                    
                    os.unlink(tmp_path)
                    
                    st.success(f"✅ Document processed successfully! Found {len(docs)} chunks.")
                    
                except Exception as e:
                    st.error(f"❌ Error: {e}")
                    st.info("💡 Click 'Check Active Models' to see which models your key supports.")
        else:
            st.warning("Please upload a document.")
    
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# --- MAIN CHAT INTERFACE ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

if st.session_state.ready:
    if prompt := st.chat_input("Ask your question about the document..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    retriever = st.session_state.retriever
                    llm = st.session_state.llm
                    
                    # --- Step A: Retrieve chunks from the document ---
                    retrieved_docs = retriever.invoke(prompt)
                    context = "\n\n".join(doc.page_content for doc in retrieved_docs)
                    
                    # --- DEBUG: Show the retrieved context in an expander ---
                    with st.expander("📄 View Retrieved Context (Debug)"):
                        if retrieved_docs:
                            st.success(f"✅ Found {len(retrieved_docs)} relevant chunks.")
                            for i, doc in enumerate(retrieved_docs):
                                st.write(f"**Chunk {i+1}:**")
                                st.write(doc.page_content[:600] + "..." if len(doc.page_content) > 600 else doc.page_content)
                                st.divider()
                        else:
                            st.error("⚠️ No chunks were retrieved! The document might be empty or the question doesn't match.")
                    
                    # --- Step B: Build history ---
                    history_text = ""
                    for msg in st.session_state.messages[:-1]:
                        role = "User" if msg["role"] == "user" else "Assistant"
                        history_text += f"{role}: {msg['content']}\n"
                    
                    # --- Step C: Prompt (with softer strictness) ---
                    system_prompt = f"""You are a helpful assistant. Answer the user's question based on the provided context and conversation history.

Guidelines:
1. If the context contains the answer, provide it clearly.
2. If the context does NOT contain the answer, say: "I don't have enough information in the document to answer this."
3. Do NOT use outside knowledge.

Context from Document:
{context}
"""
                    user_prompt = f"""Conversation History:
{history_text}

Current Question: {prompt}
"""
                    messages = [
                        SystemMessage(content=system_prompt),
                        HumanMessage(content=user_prompt)
                    ]
                    response = llm.invoke(messages)
                    ai_response = response.content
                    
                    st.write(ai_response)
                    st.session_state.messages.append({"role": "assistant", "content": ai_response})
                    
                except Exception as e:
                    st.error(f"❌ Error during chat: {e}")
                    st.info("Please reprocess the document if the error persists.")
else:
    st.info("👈 Please upload and process a document in the sidebar to start chatting.")