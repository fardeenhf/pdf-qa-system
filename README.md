# PDF Question Answering System (RAG)

This project is a Retrieval Augmented Generation based PDF Question Answering system built using Python, Streamlit, LangChain, HuggingFace embeddings, and Qdrant vector database.

The application allows users to upload a PDF document and ask questions based on the content of that document.

## Features

Upload any PDF document
Automatic text extraction
Text chunking using LangChain
Embeddings using BGE model
Vector storage with Qdrant
Retrieval Augmented Generation pipeline
Interactive chat interface using Streamlit

## Tech Stack

Python
Streamlit
LangChain
Qdrant Vector Database
HuggingFace Embeddings
Transformers

## How to Run

Clone the repository

```
git clone https://github.com/fardeenhf/pdf-qa-system.git
```

Install dependencies

```
pip install -r requirements.txt
```

Run the application

```
streamlit run app.py
```

## Project Structure

```
app.py
requirements.txt
.streamlit/
```

## Author

Mohammad Fardeen
