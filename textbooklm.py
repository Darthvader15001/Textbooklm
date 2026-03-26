import os
import streamlit as st
import ollama
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings

def generate_study_material(text_content, mode, difficulty):
    # System prompts tell Llama exactly how to behave for each mode
    system_prompts = {
        "Notes": "You are an expert educator. Create structured Cornell-style notes with headers and bullet points.",
        "Quiz": f"Generate a {difficulty} difficulty multiple-choice quiz with 5 questions and an answer key.",
        "Flashcards": "Create 5 'Front: [Term]' and 'Back: [Definition]' pairs for active recall."
    }

    # The actual API call to your local Llama 3.1
    response = ollama.chat(
        model='llama3.1',
        messages=[
            {'role': 'system', 'content': system_prompts[mode]},
            {'role': 'user', 'content': f"Based on this text, generate my {mode}: {text_content[:4000]}"} 
        ]
    )
    
    return response['message']['content']

# 1. Sidebar for Sources (The NotebookLM "Sources" Column)
with st.sidebar:
    st.title("📚 Sources")
    st.info("Uploaded documents appear here.")
    # Show a list of files currently in the vector DB
    if os.path.exists("./textbook_db"):
        st.write("✅ Physics_Chapter1.pdf")
        st.write("✅ Lecture_Notes_March.pdf")
    st.markdown("---")
    st.button("➕ Add New Source", use_container_width=True)

# 2. Main Chat Area
col1, col2, col3 = st.columns([1, 3, 1]) # Creates empty space on sides

with col2:
    st.subheader("Notes & Chat")
    # Chat logic goes here...
# --- CONFIG ---
MODEL = "perplexituah"  # Use the model you created earlier
DB_NAME = "textbook_db"

st.set_page_config(page_title="TextbookLM", layout="wide")
st.title("📚 TextbookLM")

# Sidebar for PDF Upload
with st.sidebar:
    uploaded_file = st.file_uploader("Upload your textbook (PDF)", type="pdf")
    if uploaded_file:
        with open("temp.pdf", "wb") as f:
            f.write(uploaded_file.getvalue())
        
        if st.button("Index Textbook"):
            with st.spinner("Processing pages..."):
                # 1. Load and Split PDF
                loader = PyPDFLoader("temp.pdf")
                pages = loader.load()
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
                chunks = text_splitter.split_documents(pages)
                
                # 2. Embed and Store in Vector DB
                embeddings = OllamaEmbeddings(model=MODEL)
                vector_db = Chroma.from_documents(
                    documents=chunks, 
                    embedding=embeddings, 
                    persist_directory=DB_NAME
                )
                st.success(f"Indexed {len(chunks)} chunks!")

# Chat Interface
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

if prompt := st.chat_input("Ask about your textbook..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    # 3. Retrieval
    embeddings = OllamaEmbeddings(model=MODEL)
    db = Chroma(persist_directory=DB_NAME, embedding_function=embeddings)
    docs = db.similarity_search(prompt, k=3)
    context = "\n\n".join([doc.page_content for doc in docs])

    # 4. Generate Answer
    system_msg = f"You are TextbookLM. Answer using ONLY this context:\n\n{context}"
    
    with st.chat_message("assistant"):
        response = ollama.chat(model=MODEL, messages=[
            {'role': 'system', 'content': system_msg},
            {'role': 'user', 'content': prompt}
        ])
        ans = response['message']['content']
        st.write(ans)
        st.session_state.messages.append({"role": "assistant", "content": ans})
        
        # --- STUDY STUDIO UI (Add to the bottom of your script) ---
st.divider()
st.subheader("🎓 Study Studio")

# Layout columns for a cleaner look
col1, col2 = st.columns(2)
with col1:
    study_mode = st.selectbox("What should I create?", ["Comprehensive Notes", "Quiz (5 Questions)", "Flashcards"])
with col2:
    diff = st.select_slider("Set Difficulty", ["Easy", "Medium", "Hard"])

if st.button(f"Generate {study_mode}"):
    if "processed_text" in st.session_state:
        # 1. Custom prompt construction
        if study_mode == "Comprehensive Notes":
            prompt = f"Create structured Cornell-style notes with headers and bullet points for: {st.session_state.processed_text[:5000]}"
        elif study_mode == "Quiz (5 Questions)":
            prompt = f"Create a {diff} difficulty 5-question multiple choice quiz with an answer key for: {st.session_state.processed_text[:5000]}"
        else:
            prompt = f"Create 5 active recall flashcards (Front: Question / Back: Answer) for: {st.session_state.processed_text[:5000]}"

        # 2. Trigger your existing streaming logic
        st.markdown(f"### Your {study_mode}")
        
        # NOTE: Replace 'your_streaming_function' with the name of the function 
        # you already wrote that calls ollama.chat(stream=True)
        with st.chat_message("assistant"):
            response_container = st.empty()
            full_response = ""
            
            # This is your existing loop logic adapted for the study studio
            for chunk in ollama.chat(model='llama3.1', messages=[{'role': 'user', 'content': prompt}], stream=True):
                full_response += chunk['message']['content']
                response_container.markdown(full_response + "▌")
            response_container.markdown(full_response)
            
            # 3. Add a download button for the result
            st.download_button("Download as .txt", full_response, file_name=f"{study_mode}.txt")
    else:
        st.warning("Please upload a textbook PDF first!")

