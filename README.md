# RAG Customer Support Chatbot

A local Retrieval-Augmented Generation (RAG) chatbot that answers customer-support questions for Everstorm Outfitters. The Streamlit app retrieves relevant policy text from a FAISS vector index and uses a local Ollama language model to generate grounded responses.

## Features

- Semantic search over Everstorm customer-support documents
- FAISS vector retrieval with Hugging Face embeddings
- Local response generation through Ollama
- Streamlit chat interface with conversation history
- Refusal instructions to reduce unsupported answers
- Prebuilt vector index for quick startup

## Technology

- Python 3.11
- Streamlit
- LangChain
- Hugging Face Sentence Transformers
- FAISS
- Ollama
- PyPDF

## Project Data

- `app.py` - Streamlit chatbot application
- `validate_rag.py` - Standalone command-line RAG smoke check
- `data/` - Everstorm shipping, returns, product-care, sizing, and payment/security PDFs
- `faiss_index/` - Prebuilt FAISS vector index
- `eval_results.csv` - Saved evaluation results
- `requirements.txt` - Python package dependencies
- `environment.yaml` - Conda environment configuration

## Document Sources

The Everstorm Outfitters PDFs in `data/` are synthetic sample documents. Everstorm is an imaginary store, so these policies and guides are not from a real retailer.


## Prerequisites

- Python 3.11 or Conda
- [Ollama](https://ollama.com/) running locally
- Enough disk space for the embedding and language models

Install the Ollama model used by the app:

```bash
ollama pull gemma3:1b
```

Start the Ollama service in a separate terminal and leave it running:

```bash
ollama serve
```

If you use the Ollama desktop app, opening it also starts the local service. Confirm the API is available before starting Streamlit:

```bash
curl http://localhost:11434/api/tags
```

The command should return JSON listing the locally available models. If it reports that the address is already in use, the Ollama service is likely already running.

## Installation


### UV virtual environment

```bash
uv venv .venv --python 3.11 && source .venv/bin/activate
uv pip install -r requirements.txt
```

## Run the Chatbot

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, then ask a question such as:

- What is Everstorm's return policy?
- How long does shipping take?
- How do I choose the right product size?
- How are refunds processed?

## Validate the RAG Chain

With the Python environment activated, Ollama running, and the `gemma3:1b` model installed, run:

```bash
python validate_rag.py
```

The script sends three sample questions through the same vector index, embedding model, prompt, and Ollama model as the app. It prints each answer and the retrieved document sources, and fails if retrieval returns no documents or the model returns an empty answer. This is a smoke check, not an automated measure of answer accuracy.

## How It Works

1. The app loads the prebuilt FAISS vector index.
2. A user question is converted into an embedding with `thenlper/gte-small`.
3. The retriever selects the eight most relevant document sections.
4. The retrieved context and question are sent to `gemma3:1b` through Ollama.
5. The app displays the generated answer and retains chat history for the session.

The system prompt directs the model to answer only from the retrieved context and to say that it is unsure when the documents do not contain enough information.

## Updating the Knowledge Base

The current app uses the index in `faiss_index/`. To use changed or additional PDF documents, rebuild the FAISS index by loading the documents, splitting them into chunks, creating embeddings, and saving the resulting vector store to `faiss_index/`.
