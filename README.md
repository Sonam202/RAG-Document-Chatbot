# 🤖 RAG Document Chatbot

An AI-powered chatbot that allows users to upload PDF documents and ask questions about their content using Retrieval-Augmented Generation (RAG).

## 📌 Project Overview

This project extracts text from uploaded PDFs, divides it into smaller chunks, generates embeddings and stores them using FAISS. When a user asks a question, the system retrieves relevant information and uses the Groq LLM API to generate an answer.

## 🛠️ Technologies Used

- Python
- FastAPI
- Groq LLM API
- FAISS
- Sentence Transformers
- PyPDF
- HTML, CSS and JavaScript

## ✨ Features

- Upload PDF documents.
- Extract text automatically from PDFs.
- Split text into smaller chunks.
- Generate text embeddings.
- Retrieve relevant information using FAISS.
- Generate AI-powered answers using Groq.
- Interactive chatbot interface.

## ⚙️ How It Works

1. User uploads a PDF.
2. Text is extracted and divided into chunks.
3. Chunks are converted into embeddings.
4. FAISS retrieves relevant information.
5. Groq LLM generates an answer based on the retrieved context.
6. The answer is displayed on the webpage.

## 📂 Project Structure

```text
RAG-Document-Chatbot/
│
├── data/
├── vector_store/
├── templates/
├── static/
├── app.py
├── rag_pipeline.py
├── pdf_processor.py
├── text_chunking.py
├── embeddings.py
├── vector_store.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 🚀 Installation and Setup

**1. Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Add your Groq API key**

Create a `.env` file:

```text
GROQ_API_KEY=your_api_key
```

**4. Run the application**

```bash
uvicorn app:app --reload
```

**5. Open in browser**

```text
http://127.0.0.1:8000/ui
```

## 📸 Project Screenshots

Add screenshots of:
- Chatbot interface
- PDF upload
- Question and answer output

## 🔮 Future Improvements

- Support multiple PDF documents.
- Add chat history.
- Display source page numbers.
- Deploy the chatbot online.

## 👩‍💻 Author

SONAM WAYKOS

GitHub:[ YOUR_GITHUB_PROFILE_LINK](https://github.com/Sonam202)

LinkedIn: [YOUR_LINKEDIN_PROFILE_LINK](https://www.linkedin.com/in/sonam-waykos-34093a292/)

### 1. Chatbot Homepage
![Chatbot Homepage](screenshots/chatbot_homepage.png)

### 2. PDF Upload
![PDF Upload](screenshots/pdf_upload.png)

### 3. Chatbot Answer
![Chatbot Answer](screenshots/chatbot_answer.png)
