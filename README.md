# RAG-Based Business Recommendation System for Alaska

A Retrieval-Augmented Generation (RAG) recommendation system that suggests businesses in Alaska based on user review history. The system combines semantic search via FAISS with LLM-powered re-ranking for personalized recommendations.

## Overview

This project implements a complete RAG pipeline:

1. **Data Ingestion** — Loads Google Maps business metadata (12,774 businesses) and reviews (521,515 entries) for Alaska.
2. **Document Construction** — Cleans review text, aggregates the top-3 reviews per business, and builds structured documents combining name, category, rating, description, price, and accessibility info.
3. **Embeddings** — Generates 384-dimensional embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
4. **Vector Index** — Builds a FAISS inner-product index for fast similarity search.
5. **User Profiling** — Constructs user profiles by concatenating the structured documents of businesses the user has reviewed.
6. **Retrieval** — Retrieves top-10 candidate businesses via FAISS similarity search against each user profile.
7. **LLM Re-ranking** — Uses Qwen2.5:7b-instruct (via Ollama) to re-rank the candidates and provide natural-language justifications.
8. **Evaluation** — Detects hallucinations and measures ranking changes between FAISS and LLM rankings.

## Project Structure

```
data/
├── meta-Alaska.json.gz           # Raw business metadata (JSON lines)
├── review-Alaska_10.json.gz      # Raw user reviews (JSON lines)
├── companies_processed.csv       # Merged & processed data
├── companies_index.faiss         # FAISS vector index
├── meta_embeddings.npy           # Precomputed embeddings
└── meta_index.faiss              # Additional FAISS index

sistema_RAG.ipynb                 # Main notebook with full pipeline
```

## Data

The data comes from the [Google Maps dataset](https://www.kaggle.com/datasets/ramjasmaurya/1-9m-google-maps-reviews) and is filtered to Alaska businesses. Each business record includes name, address, category, average rating, price level, description, hours, and more. Reviews include user ID, rating, text, and timestamp.

## Requirements

- Python 3.10+
- Jupyter / Google Colab
- Libraries: `pandas`, `numpy`, `sentence-transformers`, `faiss-cpu`, `langchain-ollama`, `matplotlib`
- [Ollama](https://ollama.com/) with the `qwen2.5:7b-instruct` model

## Usage

1. Open `sistema_RAG.ipynb` in Jupyter or Google Colab.
2. Run the cells sequentially. The notebook is organized in three sessions:
   - **Session 1**: Data loading, preprocessing, embedding generation, FAISS index construction
   - **Session 2**: User profiling, candidate retrieval with FAISS
   - **Session 3**: LLM re-ranking with Ollama, evaluation of results
3. If running locally, adjust the file paths in the notebook (they currently point to Google Drive).

## Results

The system retrieves top-10 business candidates per user using semantic similarity, then re-ranks the top-3 using an LLM. Evaluation across 6 test users shows:
- **0 hallucinations** — the LLM correctly only suggests businesses from the candidate list
- **~2 ranking changes per user** on average, indicating the LLM reorders candidates based on semantic relevance

## License

This project was developed for educational purposes as part of a university course on Information Retrieval and Recommendation Systems.
