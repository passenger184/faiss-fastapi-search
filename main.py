import os
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import data
import search

app = FastAPI(
    title="FAISS Semantic Search API",
    description="FastAPI backend utilizing FAISS vector index to perform local semantic search.",
    version="1.0.0"
)

# Load database and initialize/load search index on startup
documents_db = data.load_documents()
faiss_index = search.load_or_create_index(documents_db)

class DocumentCreate(BaseModel):
    text: str
    category: str

@app.get("/status")
def get_status():
    """
    Returns index status, document count, and index dimensionality.
    """
    return {
        "status": "healthy",
        "documents_count": len(documents_db),
        "index_dimension": search.EMBEDDING_DIM,
        "index_total_vectors": faiss_index.ntotal,
        "model_name": search.MODEL_NAME
    }

@app.get("/search")
def perform_search(q: str, limit: int = 4):
    """
    Semantic search endpoint. Encodes user query, searches FAISS index, and returns
    closest matching documents and similarity scores.
    """
    if not q.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Search query cannot be empty"
        )
    
    results = search.search_index(faiss_index, documents_db, q, top_k=limit)
    
    # Format results response
    formatted_results = []
    for doc, score in results:
        formatted_results.append({
            "id": doc["id"],
            "text": doc["text"],
            "category": doc["category"],
            "similarity_score": score
        })
        
    return {
        "query": q,
        "total_results": len(formatted_results),
        "results": formatted_results
    }

@app.post("/add", status_code=status.HTTP_201_CREATED)
def add_new_document(doc_in: DocumentCreate):
    """
    Appends a new document to the database, updates the FAISS index,
    and returns the created document metadata.
    """
    text = doc_in.text.strip()
    category = doc_in.category.strip()
    
    if not text or not category:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Document text and category cannot be empty."
        )
        
    # Append code to JSON DB
    new_doc = data.add_document(text, category)
    
    # Update local memory database
    documents_db.append(new_doc)
    
    # Append vector embedding to the FAISS index in memory and on disk
    search.add_document_to_index(faiss_index, text)
    
    return {
        "message": "Document indexed successfully",
        "document": new_doc
    }

@app.post("/rebuild")
def rebuild_index():
    """
    Utility endpoint to rebuild the FAISS index from the documents database.
    """
    global faiss_index
    documents_db = data.load_documents()
    faiss_index = search.build_new_index(documents_db)
    search.save_index(faiss_index)
    return {
        "message": "Index rebuilt successfully",
        "total_vectors": faiss_index.ntotal
    }

@app.get("/", response_class=HTMLResponse)
def serve_ui():
    """
    Serves a beautiful, single-page, dark-theme Semantic Search Explorer Dashboard.
    """
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>FAISS + FastAPI Semantic Search Explorer</title>
        <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=JetBrains+Mono&display=swap" rel="stylesheet">
        <style>
            :root {
                --bg-main: #0B0F19;
                --bg-card: rgba(22, 28, 45, 0.6);
                --bg-card-hover: rgba(30, 41, 69, 0.7);
                --accent-primary: #8b5cf6;
                --accent-primary-glow: rgba(139, 92, 246, 0.35);
                --accent-secondary: #06b6d4;
                --text-high: #f8fafc;
                --text-med: #94a3b8;
                --text-low: #64748b;
                --border-color: rgba(255, 255, 255, 0.08);
                --border-focus: rgba(139, 92, 246, 0.5);
                --success: #10b981;
                --neon-shadow: 0 0 15px var(--accent-primary-glow);
            }

            * {
                box-sizing: border-box;
                margin: 0;
                padding: 0;
            }

            body {
                background-color: var(--bg-main);
                background-image: 
                    radial-gradient(at 10% 10%, rgba(139, 92, 246, 0.15) 0px, transparent 50%),
                    radial-gradient(at 90% 90%, rgba(6, 182, 212, 0.12) 0px, transparent 50%);
                color: var(--text-high);
                font-family: 'Outfit', sans-serif;
                min-height: 100vh;
                padding: 2rem 1rem;
            }

            .container {
                max-width: 1100px;
                margin: 0 auto;
            }

            header {
                text-align: center;
                margin-bottom: 3rem;
            }

            header h1 {
                font-size: 2.8rem;
                font-weight: 700;
                background: linear-gradient(135deg, #a78bfa 0%, #22d3ee 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                margin-bottom: 0.5rem;
                letter-spacing: -0.5px;
            }

            header p {
                font-size: 1.1rem;
                color: var(--text-med);
                max-width: 600px;
                margin: 0 auto;
                font-weight: 300;
            }

            .explanation-tag {
                display: inline-block;
                background: rgba(139, 92, 246, 0.1);
                border: 1px solid rgba(139, 92, 246, 0.2);
                color: #c084fc;
                border-radius: 9999px;
                padding: 0.25rem 1rem;
                font-size: 0.85rem;
                margin-top: 1rem;
                font-family: 'JetBrains Mono', monospace;
            }

            /* Stats Grid */
            .stats-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
                gap: 1.5rem;
                margin-bottom: 3rem;
            }

            .stat-card {
                background: var(--bg-card);
                border: 1px solid var(--border-color);
                border-radius: 16px;
                padding: 1.5rem;
                text-align: center;
                backdrop-filter: blur(12px);
                transition: transform 0.3s cubic-bezier(0.4, 0, 0.2, 1), border-color 0.3s;
            }

            .stat-card:hover {
                transform: translateY(-4px);
                border-color: rgba(139, 92, 246, 0.3);
                background: var(--bg-card-hover);
            }

            .stat-val {
                font-size: 2rem;
                font-weight: 700;
                color: var(--text-high);
                margin-bottom: 0.25rem;
                background: linear-gradient(135deg, #ffffff 40%, rgba(255,255,255,0.7) 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }

            .stat-card:nth-child(1) .stat-val { color: #c084fc; -webkit-text-fill-color: #c084fc; }
            .stat-card:nth-child(2) .stat-val { color: #22d3ee; -webkit-text-fill-color: #22d3ee; }

            .stat-lbl {
                font-size: 0.85rem;
                text-transform: uppercase;
                color: var(--text-low);
                letter-spacing: 1px;
                font-weight: 600;
            }

            /* Layout Split */
            .main-layout {
                display: grid;
                grid-template-columns: 3fr 2fr;
                gap: 2rem;
            }

            @media(max-width: 900px) {
                .main-layout {
                    grid-template-columns: 1fr;
                }
            }

            /* Generic Card Styles */
            .panel {
                background: var(--bg-card);
                border: 1px solid var(--border-color);
                border-radius: 20px;
                padding: 2rem;
                backdrop-filter: blur(12px);
            }

            .panel-header {
                font-size: 1.25rem;
                font-weight: 600;
                margin-bottom: 1.5rem;
                border-left: 4px solid var(--accent-primary);
                padding-left: 0.75rem;
                display: flex;
                justify-content: space-between;
                align-items: center;
            }

            /* Search Panel UI */
            .search-box {
                position: relative;
                margin-bottom: 1.5rem;
            }

            .search-input {
                width: 100%;
                background: rgba(15, 23, 42, 0.8);
                border: 1.5px solid var(--border-color);
                border-radius: 12px;
                padding: 1rem 1.25rem;
                color: var(--text-high);
                font-size: 1.05rem;
                font-family: inherit;
                outline: none;
                transition: border-color 0.25s, box-shadow 0.25s;
            }

            .search-input:focus {
                border-color: var(--border-focus);
                box-shadow: var(--neon-shadow);
            }

            .search-input::placeholder {
                color: var(--text-low);
            }

            .search-pills {
                display: flex;
                flex-wrap: wrap;
                gap: 0.5rem;
                margin-top: -0.5rem;
                margin-bottom: 1.5rem;
            }

            .pill {
                background: rgba(255, 255, 255, 0.05);
                border: 1px solid var(--border-color);
                color: var(--text-med);
                padding: 0.4rem 0.85rem;
                border-radius: 9999px;
                font-size: 0.85rem;
                cursor: pointer;
                transition: all 0.25s;
                font-weight: 500;
            }

            .pill:hover {
                border-color: var(--accent-primary);
                color: var(--text-high);
                background: rgba(139, 92, 246, 0.1);
            }

            /* Suggestion tags */
            .pill.queries-pill {
                background: rgba(6, 182, 212, 0.05);
                border-color: rgba(6, 182, 212, 0.2);
                color: #22d3ee;
            }

            .pill.queries-pill:hover {
                background: rgba(6, 182, 212, 0.15);
                color: #ffffff;
            }

            /* Search Results Area */
            .results-list {
                display: flex;
                flex-direction: column;
                gap: 1rem;
            }

            .result-card {
                background: rgba(15, 23, 42, 0.4);
                border: 1px solid var(--border-color);
                border-radius: 12px;
                padding: 1.25rem;
                position: relative;
                overflow: hidden;
                transition: transform 0.2s, border-color 0.2s;
            }

            .result-card:hover {
                transform: scale(1.01);
                border-color: rgba(255, 255, 255, 0.15);
            }

            .result-card::before {
                content: '';
                position: absolute;
                left: 0;
                top: 0;
                bottom: 0;
                width: 4px;
                background: var(--accent-secondary);
            }

            .result-meta {
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 0.5rem;
                font-size: 0.8rem;
            }

            .result-cat {
                background: rgba(6, 182, 212, 0.15);
                color: #22d3ee;
                padding: 0.15rem 0.5rem;
                border-radius: 4px;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.5px;
            }

            .result-score {
                display: flex;
                align-items: center;
                gap: 0.4rem;
                font-family: 'JetBrains Mono', monospace;
                font-weight: 500;
            }

            .score-circle {
                width: 10px;
                height: 10px;
                border-radius: 50%;
                display: inline-block;
            }

            .score-high { color: var(--success); }
            .score-high-circle { background-color: var(--success); box-shadow: 0 0 8px var(--success); }
            .score-med { color: #f59e0b; }
            .score-med-circle { background-color: #f59e0b; box-shadow: 0 0 8px #f59e0b; }
            .score-low { color: var(--text-low); }
            .score-low-circle { background-color: var(--text-low); }

            .result-text {
                font-size: 0.95rem;
                line-height: 1.5;
                color: var(--text-high);
            }

            .no-results {
                text-align: center;
                color: var(--text-low);
                padding: 2.5rem;
                border: 1px dashed var(--border-color);
                border-radius: 12px;
                font-style: italic;
            }

            /* Add Form Panel */
            .form-group {
                margin-bottom: 1.25rem;
            }

            .form-label {
                display: block;
                font-size: 0.85rem;
                color: var(--text-med);
                margin-bottom: 0.5rem;
                font-weight: 500;
                text-transform: uppercase;
                letter-spacing: 0.5px;
            }

            .form-textarea {
                width: 100%;
                background: rgba(15, 23, 42, 0.8);
                border: 1.5px solid var(--border-color);
                border-radius: 10px;
                padding: 0.75rem 1rem;
                color: var(--text-high);
                font-size: 0.95rem;
                font-family: inherit;
                outline: none;
                resize: vertical;
                min-height: 100px;
                transition: border-color 0.25s, box-shadow 0.25s;
            }

            .form-textarea:focus {
                border-color: var(--border-focus);
                box-shadow: var(--neon-shadow);
            }

            .form-select {
                width: 100%;
                background: rgba(15, 23, 42, 0.8);
                border: 1.5px solid var(--border-color);
                border-radius: 10px;
                padding: 0.75rem 1rem;
                color: var(--text-high);
                font-size: 0.95rem;
                font-family: inherit;
                outline: none;
                cursor: pointer;
                transition: border-color 0.25s;
            }

            .form-select:focus {
                border-color: var(--border-focus);
            }

            .form-select option {
                background: var(--bg-main);
                color: var(--text-high);
            }

            .btn {
                width: 100%;
                padding: 0.85rem;
                border-radius: 10px;
                font-weight: 600;
                font-family: inherit;
                font-size: 0.95rem;
                cursor: pointer;
                border: none;
                transition: all 0.2s ease-in-out;
                display: flex;
                justify-content: center;
                align-items: center;
                gap: 0.5rem;
            }

            .btn-primary {
                background: linear-gradient(135deg, var(--accent-primary) 0%, #7c3aed 100%);
                color: white;
                box-shadow: 0 4px 12px rgba(139, 92, 246, 0.25);
            }

            .btn-primary:hover {
                transform: translateY(-2px);
                box-shadow: 0 6px 16px rgba(139, 92, 246, 0.4);
                background: linear-gradient(135deg, #a78bfa 0%, var(--accent-primary) 100%);
            }

            .btn-primary:active {
                transform: translateY(0);
            }

            /* Toast Notification */
            .toast {
                position: fixed;
                bottom: 2rem;
                right: 2rem;
                background: rgba(22, 28, 45, 0.95);
                border-left: 4px solid var(--success);
                border-top: 1px solid var(--border-color);
                border-bottom: 1px solid var(--border-color);
                border-right: 1px solid var(--border-color);
                padding: 1rem 1.5rem;
                border-radius: 8px;
                box-shadow: 0 10px 25px rgba(0, 0, 0, 0.5);
                color: var(--text-high);
                font-size: 0.9rem;
                transform: translateY(150%);
                transition: transform 0.3s cubic-bezier(0.16, 1, 0.3, 1);
                z-index: 1000;
                backdrop-filter: blur(8px);
                display: flex;
                align-items: center;
                gap: 0.75rem;
            }

            .toast.show {
                transform: translateY(0);
            }

            .toast-icon {
                color: var(--success);
                font-size: 1.25rem;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <header>
                <h1>FAISS Semantic Search Explorer</h1>
                <p>An interactive semantic search application leveraging Facebook AI Similarity Search (FAISS) and Sentence-Transformers on CPU.</p>
                <div class="explanation-tag">⚡ Cosine Similarity calculation by Dot Product of normalized embeddings</div>
            </header>

            <!-- Stats Bar -->
            <div class="stats-grid">
                <div class="stat-card">
                    <div class="stat-val" id="stat-docs">-</div>
                    <div class="stat-lbl">Indexed Documents</div>
                </div>
                <div class="stat-card">
                    <div class="stat-val" id="stat-dims">-</div>
                    <div class="stat-lbl">Embedding Dimensions</div>
                </div>
                <div class="stat-card">
                    <div class="stat-val" id="stat-model">-</div>
                    <div class="stat-lbl">Sentence Transformer</div>
                </div>
            </div>

            <!-- Main App Split -->
            <div class="main-layout">
                <!-- Search Workspace -->
                <div class="panel">
                    <div class="panel-header">
                        <span>Search Database</span>
                        <span style="font-size: 0.8rem; color: var(--text-low); font-weight: normal; font-family: 'JetBrains Mono', monospace;">KNN Search</span>
                    </div>

                    <div class="search-box">
                        <input type="text" id="search-input" class="search-input" placeholder="Type a concept (e.g., 'artificial intelligence' or 'working out')..." autocomplete="off">
                    </div>

                    <!-- Category suggestions / pre-cooked queries -->
                    <div class="search-pills">
                        <span class="pill queries-pill" onclick="triggerSearch('neural networks computer vision')">neural networks</span>
                        <span class="pill queries-pill" onclick="triggerSearch('quantum computing limits')">quantum entanglement</span>
                        <span class="pill queries-pill" onclick="triggerSearch('healthy meal choices')">healthy diet</span>
                        <span class="pill queries-pill" onclick="triggerSearch('controlling emotions and thoughts')">stoicism control</span>
                    </div>

                    <!-- Output Results -->
                    <div id="results-container" class="results-list">
                        <div class="no-results">Enter a search query above to perform similarity match...</div>
                    </div>
                </div>

                <!-- Add Documents Workspace -->
                <div class="panel" style="height: fit-content;">
                    <div class="panel-header">
                        <span>Add to Vector Index</span>
                    </div>

                    <form id="add-document-form" onsubmit="handleIndexSubmit(event)">
                        <div class="form-group">
                            <label class="form-label" for="doc-text">Document Content (Text)</label>
                            <textarea id="doc-text" class="form-textarea" placeholder="Enter paragraph or sentence to embed..." required></textarea>
                        </div>

                        <div class="form-group">
                            <label class="form-label" for="doc-cat">Category</label>
                            <select id="doc-cat" class="form-select" required>
                                <option value="Technology">Technology</option>
                                <option value="Science">Science</option>
                                <option value="Health">Health</option>
                                <option value="Philosophy">Philosophy</option>
                            </select>
                        </div>

                        <button type="submit" class="btn btn-primary" id="index-btn">
                            <span id="btn-text">Index New Text</span>
                        </button>
                    </form>
                </div>
            </div>
        </div>

        <!-- Toast Notifications -->
        <div id="toast" class="toast">
            <span class="toast-icon">✓</span>
            <span id="toast-message">Document indexed successfully!</span>
        </div>

        <script>
            // Elements
            const searchInput = document.getElementById('search-input');
            const resultsContainer = document.getElementById('results-container');
            const statDocs = document.getElementById('stat-docs');
            const statDims = document.getElementById('stat-dims');
            const statModel = document.getElementById('stat-model');
            const addForm = document.getElementById('add-document-form');
            const btnText = document.getElementById('btn-text');
            const indexBtn = document.getElementById('index-btn');
            
            let searchTimeout = null;

            // Fetch app statistics at start
            async function fetchStats() {
                try {
                    const response = await fetch('/status');
                    const data = await response.json();
                    
                    statDocs.textContent = data.documents_count;
                    statDims.textContent = data.index_dimension;
                    statModel.textContent = data.model_name.slice(0, 15) + '...';
                } catch (error) {
                    console.error("Error fetching status stats:", error);
                }
            }

            // Perform live API search
            async function performSearch(query) {
                if (!query.trim()) {
                    resultsContainer.innerHTML = '<div class="no-results">Enter a search query above to perform similarity match...</div>';
                    return;
                }

                resultsContainer.innerHTML = '<div class="no-results" style="border: none;">Computing embedding and searching FAISS index...</div>';

                try {
                    const response = await fetch('/search?q=' + encodeURIComponent(query));
                    const data = await response.json();
                    
                    if (data.results && data.results.length > 0) {
                        resultsContainer.innerHTML = '';
                        data.results.forEach(item => {
                            // Map score level (above 0.7 high, 0.4-0.7 medium, <0.4 low)
                            let level = 'low';
                            let pct = Math.round(item.similarity_score * 100);
                            // Ensure display is safe between 0-100%
                            pct = Math.max(0, Math.min(100, pct));
                            
                            if (item.similarity_score >= 0.70) level = 'high';
                            else if (item.similarity_score >= 0.40) level = 'med';

                            const card = document.createElement('div');
                            card.className = 'result-card';
                            card.innerHTML = `
                                <div class="result-meta">
                                    <span class="result-cat">${item.category}</span>
                                    <span class="result-score score-${level}">
                                        <span class="score-circle score-${level}-circle"></span>
                                        ${pct}% Match (${item.similarity_score.toFixed(3)})
                                    </span>
                                </div>
                                <div class="result-text">${item.text}</div>
                            `;
                            resultsContainer.appendChild(card);
                        });
                    } else {
                        resultsContainer.innerHTML = '<div class="no-results">No matches found in vector space.</div>';
                    }
                } catch (error) {
                    console.error("Search failed:", error);
                    resultsContainer.innerHTML = '<div class="no-results" style="color: #ef4444;">Search request error. Check server log.</div>';
                }
            }

            // Click suggestion trigger
            function triggerSearch(text) {
                searchInput.value = text;
                performSearch(text);
            }

            // Input query listener (with debounce)
            searchInput.addEventListener('input', (e) => {
                clearTimeout(searchTimeout);
                const query = e.target.value;
                searchTimeout = setTimeout(() => {
                    performSearch(query);
                }, 300);
            });

            // Indexing Submission Form
            async function handleIndexSubmit(event) {
                event.preventDefault();
                const text = document.getElementById('doc-text').value;
                const category = document.getElementById('doc-cat').value;

                // Disable form elements during fetch
                indexBtn.disabled = true;
                btnText.textContent = "Encoding & Indexing...";

                try {
                    const response = await fetch('/add', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ text, category })
                    });

                    if (response.ok) {
                        showToast("Text embedded and added to FAISS successfully!");
                        addForm.reset();
                        await fetchStats();
                        // Re-trigger search to update matching items if search input is filled
                        if (searchInput.value) performSearch(searchInput.value);
                    } else {
                        const err = await response.json();
                        alert("Index failed: " + (err.detail || "Server error"));
                    }
                } catch (e) {
                    console.error(e);
                    alert("Index failed: Request error.");
                } finally {
                    indexBtn.disabled = false;
                    btnText.textContent = "Index New Text";
                }
            }

            // Show Toast Notification
            function showToast(message) {
                const toast = document.getElementById('toast');
                document.getElementById('toast-message').textContent = message;
                toast.classList.add('show');
                setTimeout(() => {
                    toast.classList.remove('show');
                }, 3000);
            }

            // Init
            fetchStats();
        </script>
    </body>
    </html>
    """
    return html_content