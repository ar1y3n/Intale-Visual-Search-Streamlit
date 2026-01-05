import streamlit as st
from PIL import Image
import torch
import numpy as np
import os
from src.search import ImageSearchEngine, GoogleLensEngine
from torchvision import datasets
import time

# Page Config
st.set_page_config(
    page_title="VisualLens | Similarity Search",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Look
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Outfit:wght@300;400;600&display=swap');

    :root {
        --primary-color: #6366f1;
        --bg-glass: rgba(255, 255, 255, 0.05);
        --border-glass: rgba(255, 255, 255, 0.1);
    }

    .main {
        font-family: 'Inter', sans-serif;
    }

    h1, h2, h3 {
        font-family: 'Outfit', sans-serif;
        font-weight: 600;
        letter-spacing: -0.02em;
    }

    .stApp {
        background: radial-gradient(circle at top right, #1e1b4b, #0f172a);
        color: #f8fafc;
    }

    /* Glassmorphism Card */
    .glass-card {
        background: var(--bg-glass);
        backdrop-filter: blur(12px);
        border: 1px solid var(--border-glass);
        border-radius: 16px;
        padding: 24px;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        height: 100%;
    }

    .glass-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
        border-color: var(--primary-color);
    }

    /* Modern Button */
    .stButton > button {
        background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 12px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
        width: 100%;
    }

    .stButton > button:hover {
        opacity: 0.9;
        transform: scale(1.02);
        box-shadow: 0 0 20px rgba(99, 102, 241, 0.4);
    }

    /* File Uploader Customization */
    .stFileUploader {
        border: 2px dashed var(--border-glass);
        border-radius: 16px;
        padding: 20px;
    }

    /* Metric Styling */
    [data-testid="stMetricValue"] {
        font-family: 'Outfit', sans-serif;
        font-size: 1.5rem;
        color: #818cf8;
    }

    /* Image Result Container */
    .result-container {
        text-align: center;
        border-radius: 12px;
        overflow: hidden;
        margin-bottom: 10px;
    }
    
    /* Center text */
    .centered-text {
        text-align: center;
    }

    /* Badge */
    .badge {
        padding: 4px 12px;
        border-radius: 20px;
        background: rgba(99, 102, 241, 0.2);
        color: #a5b4fc;
        font-size: 0.75rem;
        font-weight: 600;
        border: 1px solid rgba(99, 102, 241, 0.3);
        display: inline-block;
        margin-top: 8px;
    }

    .price-tag {
        color: #4ade80;
        font-weight: 700;
        font-size: 1.1rem;
        margin-top: 5px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Search Engine
@st.cache_resource
def load_local_engine():
    # Check if model and index exist before initializing
    if not os.path.exists('model.pth') or not os.path.exists('index/fashion_mnist.index'):
        return None
    return ImageSearchEngine()

@st.cache_resource
def load_dataset():
    # Only load if needed to save memory
    return datasets.FashionMNIST(root='./data', train=False, download=True)

# Sidebar
with st.sidebar:
    st.markdown("<h2 style='text-align: center;'>Settings</h2>", unsafe_allow_html=True)
    st.markdown("---")
    
    search_mode = st.radio("Search Mode", ["Local (FashionMNIST)", "Global (Google Lens)"])
    
    if search_mode == "Local (FashionMNIST)":
        num_results = st.slider("Max Results", 5, 20, 10)
        show_metrics = st.checkbox("Show Distance Metrics", value=True)
        local_engine = load_local_engine()
        dataset = load_dataset() # Load dataset for local mode
        if local_engine is None:
            st.error("🚨 Model or Index not found! Please run training and indexing first.")
            st.code("python src/train.py\npython src/index_images.py")
    else:
        st.markdown("### 🔑 API Config")
        lens_engine = GoogleLensEngine()
        
        if lens_engine.api_key:
            st.success("✅ API Key loaded from backend")
            serpapi_key = lens_engine.api_key
        else:
            serpapi_key = st.text_input("SerpApi Key", type="password", help="Get your key at serpapi.com")
            if not serpapi_key:
                st.warning("Please enter your SerpApi key to use Google Lens search or set it in .env")
            lens_engine.api_key = serpapi_key
    
    st.markdown("---")
    st.markdown("### About")
    if search_mode == "Local (FashionMNIST)":
        st.info("Uses a local ResNet + FAISS index trained on FashionMNIST.")
    else:
        st.info("Uses Google Lens via SerpApi for real-world visual product discovery.")

# Title Section
st.markdown("<div class='centered-text'>", unsafe_allow_html=True)
st.title("✨ VisualLens")
mode_desc = "Global Search Enabled (Google Lens)" if search_mode == "Global (Google Lens)" else "Local Fashion Search"
st.markdown(f"<p style='font-size: 1.2rem; color: #94a3b8; margin-bottom: 2rem;'>{mode_desc}</p>", unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)

# Main Interaction Area
col_input, col_info = st.columns([1, 1])

# Initialize session state for query image
if 'selected_sample' not in st.session_state:
    st.session_state.selected_sample = None

with col_input:
    st.markdown("### 📤 Upload Image")
    uploaded_file = st.file_uploader("", type=["jpg", "png", "jpeg"])
    
    if uploaded_file is not None:
        st.session_state.selected_sample = None
    
    # Sample images only for Local mode or as generic samples
    st.markdown("### 🎨 Try with Samples")
    sample_cols = st.columns(5)
    sample_indices = [0, 10, 25, 40, 50]
    
    # We always need dataset for samples regardless of mode
    temp_dataset = load_dataset()
    for i, idx in enumerate(sample_indices):
        img, _ = temp_dataset[idx]
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img.numpy(), mode='L')
        
        with sample_cols[i]:
            if st.button(f"S{i+1}", key=f"sample_{idx}"):
                st.session_state.selected_sample = img
                st.rerun()

with col_info:
    st.markdown("### 👁️ Selection")
    query_img = None
    
    if uploaded_file is not None:
        # For Lens, keep color. For Local, convert to L.
        query_img = Image.open(uploaded_file)
        if search_mode == "Local (FashionMNIST)":
            query_img = query_img.convert('L')
    elif st.session_state.selected_sample is not None:
        query_img = st.session_state.selected_sample
    
    if query_img:
        st.markdown("<div class='glass-card' style='text-align: center;'>", unsafe_allow_html=True)
        st.image(query_img, caption="Query Image", width=250)
        if st.button("🚀 Find Similar Items"):
            st.session_state.do_search = True
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown("""
            <div class='glass-card' style='height: 250px; display: flex; align-items: center; justify-content: center; color: #64748b;'>
                Select an image to start searching
            </div>
        """, unsafe_allow_html=True)

# Search Logic
if st.session_state.get('do_search', False) and query_img:
    st.session_state.do_search = False
    st.markdown("---")
    st.markdown(f"### 🎯 Results")
    
    with st.spinner("Searching..."):
        start_time = time.time()
        results = []
        if search_mode == "Local (FashionMNIST)":
            if local_engine is None:
                st.error("Local search engine not initialized. Please check model/index files.")
            else:
                indices, distances, _ = local_engine.search(query_img, k=num_results)
                for i, idx in enumerate(indices):
                    res_img, _ = dataset[idx]
                    if not isinstance(res_img, Image.Image):
                        res_img = Image.fromarray(res_img.numpy(), mode='L')
                    results.append({
                        "image": res_img,
                        "metric": f"Dist: {distances[i]:.3f}" if show_metrics else None,
                        "title": f"Item #{idx}"
                    })
        else: # Global (Google Lens)
            if not serpapi_key:
                st.error("SerpApi Key is required for Global Search.")
            else:
                lens_results = lens_engine.search(query_img)
                if isinstance(lens_results, dict) and "error" in lens_results:
                    st.error(f"Search failed: {lens_results['error']}")
                else:
                    results = lens_results
        
        search_time = time.time() - start_time
    
    if results:
        st.markdown(f"<p style='color: #94a3b8; font-size: 0.8rem;'>Found {len(results)} matches in {search_time:.4f}s</p>", unsafe_allow_html=True)
        
        cols_per_row = 4 if search_mode == "Global (Google Lens)" else 5
        for i in range(0, len(results), cols_per_row):
            res_cols = st.columns(cols_per_row)
            for j in range(cols_per_row):
                idx = i + j
                if idx < len(results):
                    item = results[idx]
                    with res_cols[j]:
                        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                        if search_mode == "Local (FashionMNIST)":
                            st.image(item["image"], use_container_width=True)
                            if item["metric"]:
                                st.markdown(f"<div class='badge'>{item['metric']}</div>", unsafe_allow_html=True)
                        else:
                            st.image(item["thumbnail"], use_container_width=True)
                            st.markdown(f"**{item['title'][:50]}...**")
                            st.markdown(f"<small>Source: {item['source']}</small>", unsafe_allow_html=True)
                            if item["price"]:
                                st.markdown(f"<div class='price-tag'>{item['currency'] or '$'}{item['price']}</div>", unsafe_allow_html=True)
                            st.link_button("View Offer", item["link"])
                        st.markdown("</div>", unsafe_allow_html=True)
