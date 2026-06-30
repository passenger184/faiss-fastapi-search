import os
import json
from typing import List, Dict, Any

# Path to the local JSON database
DB_PATH = "documents.json"

# Seed data to pre-populate the project with interesting concepts for semantic search
SEED_DOCUMENTS = [
    {
        "id": 0,
        "text": "Artificial intelligence and machine learning are transforming modern industries by automating complex decision-making processes.",
        "category": "Technology"
    },
    {
        "id": 1,
        "text": "Deep learning models, particularly neural networks, excel at computer vision and processing natural human languages.",
        "category": "Technology"
    },
    {
        "id": 2,
        "text": "Quantum computing utilizes superposition and entanglement to solve mathematical problems that are intractable for classical computers.",
        "category": "Science"
    },
    {
        "id": 3,
        "text": "The theory of general relativity describes gravity not as a force, but as a curvature of spacetime caused by mass and energy.",
        "category": "Science"
    },
    {
        "id": 4,
        "text": "A balanced diet rich in whole foods, leafy greens, and lean proteins provides the essential nutrients needed for physical well-being.",
        "category": "Health"
    },
    {
        "id": 5,
        "text": "Aerobic exercise like running, swimming, or cycling strengthens the cardiovascular system and boosts mental clarity.",
        "category": "Health"
    },
    {
        "id": 6,
        "text": "Stoic philosophy teaches that while we cannot control external events, we have complete control over our own thoughts and reactions.",
        "category": "Philosophy"
    },
    {
        "id": 7,
        "text": "Existentialism emphasizes individual freedom and choice, suggesting that people must define their own meaning in life.",
        "category": "Philosophy"
    }
]

def load_documents(filepath: str = DB_PATH) -> List[Dict[str, Any]]:
    """
    Loads documents from the local JSON database file. 
    If the file does not exist, populates it with SEED_DOCUMENTS.
    """
    if not os.path.exists(filepath):
        save_documents(SEED_DOCUMENTS, filepath)
        return SEED_DOCUMENTS
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading JSON database: {e}. Falling back to default list.")
        return SEED_DOCUMENTS

def save_documents(documents: List[Dict[str, Any]], filepath: str = DB_PATH) -> None:
    """
    Saves documents to the local JSON database file.
    """
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(documents, f, indent=4, ensure_ascii=False)
    except Exception as e:
        print(f"Error saving to JSON database: {e}")

def add_document(text: str, category: str, filepath: str = DB_PATH) -> Dict[str, Any]:
    """
    Adds a new document to the database, auto-generating a unique ID.
    Saves back to the local database file.
    """
    documents = load_documents(filepath)
    new_id = max([doc["id"] for doc in documents]) + 1 if documents else 0
    
    new_doc = {
        "id": new_id,
        "text": text,
        "category": category
    }
    
    documents.append(new_doc)
    save_documents(documents, filepath)
    return new_doc