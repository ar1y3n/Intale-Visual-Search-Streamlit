try:
    import faiss
except ImportError:
    faiss = None

import torch
import numpy as np
import pickle
import os
import requests
import base64
from io import BytesIO
from dotenv import load_dotenv

load_dotenv()

try:
    from src.model import EmbeddingNet
    from src.dataset import get_transforms
except ImportError:
    from model import EmbeddingNet
    from dataset import get_transforms
from PIL import Image

class ImageSearchEngine:
    def __init__(self, model_path='model.pth', index_path='index/fashion_mnist.index', labels_path='index/labels.pkl'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load Model
        self.model = EmbeddingNet()
        if model_path:
            try:
                self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            except FileNotFoundError:
                print("Model file not found, using random weights (for testing only)")
        self.model.to(self.device)
        self.model.eval()
        
        # Load Index
        try:
            import faiss
            self.index = faiss.read_index(index_path)
            self.backend = 'faiss'
        except (ImportError, RuntimeError):
            # Fallback or if file is a pickle (sklearn)
            if os.path.exists(index_path):
                with open(index_path, 'rb') as f:
                    self.index = pickle.load(f)
                self.backend = 'sklearn'
            else:
                self.index = None
                self.backend = None
        
        # Load Labels
        if os.path.exists(labels_path):
            with open(labels_path, 'rb') as f:
                self.labels = pickle.load(f)
        else:
            self.labels = None
            
        self.transform = get_transforms()

    def search(self, query_img, k=5):
        """
        query_img: PIL Image
        """
        if self.index is None:
            return [], [], []
            
        # Preprocess
        img_tensor = self.transform(query_img).unsqueeze(0).to(self.device)
        
        # Get Embedding
        with torch.no_grad():
            embedding = self.model(img_tensor).cpu().numpy()
            
        # Search
        if self.backend == 'faiss':
            distances, indices = self.index.search(embedding, k)
            return indices[0], distances[0], self.labels[indices[0]]
        else:
            distances, indices = self.index.kneighbors(embedding, n_neighbors=k)
            return indices[0], distances[0], self.labels[indices[0]]

class GoogleLensEngine:
    """
    Automated Visual Search using Google Lens via SerpApi
    """
    def __init__(self, api_key=None):
        raw_key = api_key or os.getenv("SERPAPI_API_KEY")
        if raw_key:
            # Strip spaces and quotes which users often add in .env files
            self.api_key = raw_key.strip().strip('"').strip("'").strip()
        else:
            self.api_key = None
        
    def _upload_to_tmpfiles(self, image):
        """
        Uploads an image to tmpfiles.org to get a public URL.
        Returns the direct download URL.
        """
        try:
            buffered = BytesIO()
            image.save(buffered, format="JPEG")
            buffered.seek(0)
            
            files = {'file': ('query.jpg', buffered, 'image/jpeg')}
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            
            response = requests.post('https://tmpfiles.org/api/v1/upload', files=files, headers=headers)
            response.raise_for_status()
            
            data = response.json()
            url = data.get('data', {}).get('url')
            
            if url:
                # Convert to direct download link (tmpfiles.org pattern: /123/name -> /dl/123/name)
                return url.replace("tmpfiles.org/", "tmpfiles.org/dl/")
            return None
        except Exception as e:
            print(f"Upload failed: {e}")
            return None

    def search(self, query_img):
        """
        query_img: PIL Image
        """
        if not self.api_key or self.api_key == "your_api_key_here":
            return {"error": "Invalid API Key. Please replace the placeholder in the .env file with your actual SerpApi key (from serpapi.com)."}

        # 1. Upload Image to get URL (SerpApi Google Lens requires public URL)
        image_url = self._upload_to_tmpfiles(query_img)
        if not image_url:
            return {"error": "Failed to upload image to temporary storage. Google Lens requires a public URL."}
            
        try:
            from serpapi import GoogleSearch
            
            params = {
                "engine": "google_lens",
                "api_key": self.api_key,
                "url": image_url
            }
            
            search = GoogleSearch(params)
            results = search.get_dict()
            
            if "error" in results:
                return {"error": results["error"]}
                
            # Extract relevant results
            visual_matches = results.get("visual_matches", [])
            processed_results = []
            
            for match in visual_matches:
                processed_results.append({
                    "title": match.get("title"),
                    "link": match.get("link"),
                    "thumbnail": match.get("thumbnail"),
                    "source": match.get("source"),
                    "price": match.get("price", {}).get("extracted_value") if match.get("price") else None,
                    "currency": match.get("price", {}).get("currency") if match.get("price") else None
                })
                
            return processed_results[:20] # Limit to top 20
            
        except Exception as e:
            return {"error": f"SerpApi Request failed: {str(e)}"}
