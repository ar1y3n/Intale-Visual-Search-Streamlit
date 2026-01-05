# Image Similarity Search System

A Deep Learning based image similarity search engine using Triplet Networks. This system learns visual embeddings from images and retrieves the most similar images from a database without using any tags or metadata.

## Features
- **Deep Learning**: Uses a Triplet Network with ResNet18 backbone.
- **Visual Embeddings**: Maps images to a 128-dimensional vector space.
- **Efficient Search**: Uses FAISS for fast similarity search.
- **Interactive UI**: Streamlit-based web interface for easy testing.

## Setup

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the Model**
   Trains the network on FashionMNIST (or your custom dataset).
   ```bash
   python src/train.py --epochs 5 --batch-size 64
   ```
   *Note: For a quick demo, you can run with fewer epochs.*

3. **Index Images**
   Generates embeddings for the database and builds the FAISS index.
   ```bash
   python src/index_images.py
   ```

4. **Run the App**
   Starts the Streamlit UI.
   ```bash
   streamlit run app.py
   ```

## Project Structure
- `src/dataset.py`: Data loading and Triplet sampling.
- `src/model.py`: CNN Backbone and Embedding Network.
- `src/loss.py`: Triplet Margin Loss.
- `src/train.py`: Training loop.
- `src/index_images.py`: Embedding generation and indexing.
- `src/search.py`: Search engine logic.
- `app.py`: Frontend UI.

## Usage
1. Open the Streamlit app in your browser.
2. Upload an image (e.g., a shoe or shirt).
3. The system will display the top 5 most visually similar images from the database.
