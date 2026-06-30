# ⚡ Semantic Search With FAISS + FastAPI (Google Colab Ready)

An interactive semantic search application designed to demonstrate vector similarity matching. It leverages **FastAPI** for core API endpoints, **FAISS (Facebook AI Similarity Search)** for high-performance CPU indexing, and **Sentence-Transformers** (`all-MiniLM-L6-v2`) for generating local sentence embeddings.

---

## 🚀 Run Instantly in Google Colab (Recommended)

Since vector models and FAISS libraries can be heavy, you can run this project completely in the cloud with zero local setup:

1. Create a Git repository on GitHub and push the code files (`main.py`, `search.py`, `data.py`, `requirements.txt`, `Colab_Notebook.ipynb`, `.gitignore`).
2. Open **[Google Colab](https://colab.research.google.com/)**, click **File** > **Upload Notebook**, and select the `Colab_Notebook.ipynb` file from this project.
3. Replace the GitHub repository URL in the first notebook cell with your own repository link (to clone the files).
4. Run the notebook cells in order. The notebook will automatically launch the server in the background and output a public **localtunnel** link (e.g. `https://xxxx.loca.lt`) to open the web UI!

---

## 💻 Running Locally (Optional)

If you have Python 3 and wish to run locally:

1. **Create and Activate a Virtual Environment:**
   ```bash
   python3 -m venv .venv
   source .venv/activate
   ```
2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Launch Uvicorn Server:**
   ```bash
   uvicorn main:app --reload
   ```
4. **Access UI Dashboard:**
   Open your browser to [http://127.0.0.1:8000](http://127.0.0.1:8000)

---

## 🛠️ Project Structure

* **`Colab_Notebook.ipynb`**: The quickstart notebook that clones the project, installs dependencies, gets the Colab instance external IP, and routes uvicorn via localtunnel.
* **`main.py`**: The FastAPI application serving REST endpoints (`/search`, `/add`, `/status`) and the responsive, glassmorphic dark-theme search UI.
* **`search.py`**: Embeddings engine utilizing `all-MiniLM-L6-v2` and FAISS CPU indexing to search pre-normalized vectors with high speed.
* **`data.py`**: Seed text dataset management and loading/saving utility for the local JSON backup (`documents.json`).
* **`requirements.txt`**: List of Python dependency packages.
* **`.gitignore`**: Git control file directing Git which build assets to ignore when uploading.

---

## 📤 GitHub Upload Guide

To keep your GitHub repository clean, avoid pushing machine-specific virtual environments, compiled caches, or runtime database backups. The `.gitignore` is configured to handle this automatically:

### ✅ Upload to GitHub:
* `main.py`
* `search.py`
* `data.py`
* `requirements.txt`
* `Colab_Notebook.ipynb`
* `.gitignore`
* `README.md`

### ❌ Excluded from GitHub (Do NOT Upload):
* **`.venv/`** or **`venv/`**: Contains python packages (like PyTorch and FAISS) which total 1GB+ and will crash Git sync. Let others install them fresh via `requirements.txt`.
* **`__pycache__/`**: Python bytecode generated at runtime.
* **`faiss_index.bin`**: Serialized binary vector catalog (the server builds this dynamically on start).
* **`documents.json`**: Local DB cache.
