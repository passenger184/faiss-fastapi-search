import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Tuple

# Vector embedding dimension (all-MiniLM-L6-v2 outputs 384-dimensional vectors)
EMBEDDING_DIM = 384
INDEX_PATH = "faiss_index.bin"
MODEL_NAME = "all-MiniLM-L6-v2"

# Global lazy-loaded embedding model to save memory/resource usage at start
_model = None

def get_embedding_model() -> SentenceTransformer:
    """
    Lazy loads and returns the SentenceTransformer embedding model.
    """
    global _model
    if _model is None:
        print(f"Loading embedding model '{MODEL_NAME}'...")
        _model = SentenceTransformer(MODEL_NAME)
        print("Model loaded successfully!")
    return _model

def generate_embeddings(texts: List[str]) -> np.ndarray:
    """
    Encodes list of texts into L2-normalized embeddings,
    which allows dot product to represent cosine similarity.
    """
    model = get_embedding_model()
    # encode with normalize_embeddings=True automatically structures output vectors with norm = 1.0
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    # Ensure standard float32 numpy array for FAISS compatibility
    return np.array(embeddings, dtype=np.float32)

def build_new_index(documents: List[Dict[str, Any]]) -> faiss.IndexFlatIP:
    """
    Generates embeddings for all documents and constructs a new FAISS Flat Inner Product index.
    """
    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    if not documents:
        return index
    
    texts = [doc["text"] for doc in documents]
    embeddings = generate_embeddings(texts)
    index.add(embeddings)
    return index

def save_index(index: faiss.IndexFlatIP, filepath: str = INDEX_PATH) -> None:
    """
    Saves the FAISS index to disk.
    """
    try:
        faiss.write_index(index, filepath)
        print(f"FAISS index successfully saved to {filepath}")
    except Exception as e:
        print(f"Error saving FAISS index: {e}")

def load_or_create_index(documents: List[Dict[str, Any]], filepath: str = INDEX_PATH) -> faiss.IndexFlatIP:
    """
    Loads FAISS index from disk if it exists and matches document size,
    otherwise builds a new one and saves it.
    """
    if os.path.exists(filepath):
        try:
            index = faiss.read_index(filepath)
            # Verify if index matches the database size
            if index.ntotal == len(documents):
                print(f"Successfully loaded existing FAISS index containing {index.ntotal} vectors.")
                return index
            else:
                print(f"Index size ({index.ntotal}) differs from database size ({len(documents)}). Rebuilding index.")
        except Exception as e:
            print(f"Failed to read index from {filepath}: {e}. Rebuilding index.")
    
    # Rebuild since check failed or file did not exist
    index = build_new_index(documents)
    save_index(index, filepath)
    return index

def add_document_to_index(index: faiss.IndexFlatIP, text: str, filepath: str = INDEX_PATH) -> None:
    """
    Embeds a single new document and appends it to the FAISS index in-place,
    and updates the serialized index file.
    """
    embeddings = generate_embeddings([text])
    index.add(embeddings)
    save_index(index, filepath)
    print(f"Added new vector to FAISS index. Total vectors: {index.ntotal}")

def search_index(
    index: faiss.IndexFlatIP, 
    documents: List[Dict[str, Any]], 
    query: str, 
    top_k: int = 3
) -> List[Tuple[Dict[str, Any], float]]:
    """
    Encodes query, searches FAISS index, and returns matching documents paired with their
    cosine similarity scores (dot product of pre-normalized embeddings).
    """
    if index.ntotal == 0 or not documents:
        return []
        
    query_vector = generate_embeddings([query])
    
    # Bound top_k to existing document count
    actual_k = min(top_k, index.ntotal)
    if actual_k <= 0:
        return []
        
    # FAISS search returns similarity scores and document indices
    # distances shape: (1, actual_k), indices shape: (1, actual_k)
    scores, indices = index.search(query_vector, actual_k)
    
    results = []
    # Flat lists for iterating
    scores_flat = scores[0]
    indices_flat = indices[0]
    
    for i, idx in enumerate(indices_flat):
        # FAISS index matches positions in the documents list (loaded in order)
        if 0 <= idx < len(documents):
            doc = documents[idx]
            # Convert float32 numpy to native float, clamp score between -1 and 1
            similarity = max(-1.0, min(1.0, float(scores_flat[i])))
            results.append((doc, similarity))
            
    return results