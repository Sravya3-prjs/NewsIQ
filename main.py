import streamlit as st
import os
import pickle
# from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredURLLoader
import faiss
from google import genai
import numpy as np

# --- Load environment variables ---
# load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")

st.title("NewsIQ: News Article Research Tool with Gemini")
st.sidebar.title("News Article URLs")

# --- Sidebar URL inputs ---
urls = [st.sidebar.text_input(f"URL {i+1}") for i in range(3)]
process_url_clicked = st.sidebar.button("Process URLs")
file_path = "faiss_store_gemini.pkl"

main_placeholder = st.empty()

# --- Embedding model (numeric-aware) ---
embed_model = SentenceTransformer("multi-qa-MiniLM-L6-cos-v1")

# --- Process URLs and build FAISS index ---
if process_url_clicked:
    urls = [url for url in urls if url]
    if not urls:
        st.warning("Please enter at least one URL!")
    else:
        loader = UnstructuredURLLoader(urls=urls)
        main_placeholder.text("Data Loading...")
        data = loader.load()

        text_splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", ".", ","],
            chunk_size=500,
            chunk_overlap=50
        )
        docs = text_splitter.split_documents(data)
        texts = [d.page_content for d in docs]

        # --- FAISS Vector Index ---
        vectors = embed_model.encode(texts, convert_to_numpy=True)
        dim = vectors.shape[1]
        index = faiss.IndexFlatL2(dim)
        index.add(vectors)

        # --- Save index and texts ---
        with open(file_path, "wb") as f:
            pickle.dump((index, texts), f)

        st.success("Embedding Vector Store Built ✅")

# --- Querying ---
query = main_placeholder.text_input("Question:")
if query and os.path.exists(file_path):
    with open(file_path, "rb") as f:
        index, texts = pickle.load(f)

    # --- Encode query and search ---
    q_emb = embed_model.encode([query], convert_to_numpy=True)
    D, I = index.search(q_emb, k=5)  # retrieve top 5 chunks for better context

    # --- Combine retrieved context ---
    context = "\n\n".join([texts[i] for i in I[0]])

    # Optional: Print retrieved chunks for debugging
    # st.text("Retrieved Chunks:\n" + context)

    # --- Prepare prompt for Gemini ---
    prompt = f"Context:\n{context}\n\nQuestion: {query}\nAnswer clearly and concisely."

    # --- Generate response using Gemini ---
    try:
        client = genai.Client(api_key=API_KEY)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
        st.header("Answer")
        st.write(response.text)
    except Exception as e:
        st.error(f"Error generating content: {e}")
