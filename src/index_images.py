import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
try:
    import faiss
except ImportError:
    faiss = None

import os
import pickle
from model import EmbeddingNet
from dataset import get_transforms

def generate_embeddings(model, loader, device):
    model.eval()
    embeddings = []
    labels = []
    
    with torch.no_grad():
        for data, target in loader:
            data = data.to(device)
            emb = model(data)
            embeddings.append(emb.cpu().numpy())
            labels.append(target.numpy())
            
    embeddings = np.concatenate(embeddings)
    labels = np.concatenate(labels)
    return embeddings, labels

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load Model
    model = EmbeddingNet()
    model_path = 'model.pth'
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("Loaded trained model.")
    else:
        print("Warning: model.pth not found. Using random weights.")
    
    model.to(device)

    # Load Dataset (Test set for indexing/database)
    transform = get_transforms()
    # We use the test set as our "database" of images to search against
    dataset = datasets.FashionMNIST(root='./data', train=False, transform=transform, download=True)
    loader = DataLoader(dataset, batch_size=64, shuffle=False)

    print("Generating embeddings...")
    embeddings, labels = generate_embeddings(model, loader, device)
    print(f"Generated embeddings shape: {embeddings.shape}")

    # Build Index
    try:
        import faiss
        d = embeddings.shape[1]
        index = faiss.IndexFlatL2(d)
        index.add(embeddings)
        print(f"Indexed {index.ntotal} images using FAISS.")
        
        if not os.path.exists('index'):
            os.makedirs('index')
        faiss.write_index(index, 'index/fashion_mnist.index')
        
    except ImportError:
        print("FAISS not found. Falling back to Scikit-Learn NearestNeighbors.")
        from sklearn.neighbors import NearestNeighbors
        index = NearestNeighbors(n_neighbors=20, metric='euclidean')
        index.fit(embeddings)
        
        if not os.path.exists('index'):
            os.makedirs('index')
            
        with open('index/fashion_mnist.index', 'wb') as f:
            pickle.dump(index, f)

    # Save labels/metadata
    with open('index/labels.pkl', 'wb') as f:
        pickle.dump(labels, f)
        
    print("Index and metadata saved to ./index/")

if __name__ == '__main__':
    main()
