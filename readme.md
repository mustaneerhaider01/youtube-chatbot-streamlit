# YouTube RAG Chatbot

A Generative AI-powered chatbot that allows users to chat with any YouTube video transcript using Retrieval-Augmented Generation (RAG).

Users can paste a YouTube video URL, and the app fetches the transcript, processes it, creates a vector store, and enables question-answering through an interactive Streamlit chat interface.

## Demo

Add your demo video or screenshots here.

## Features

- Paste a YouTube video URL and extract the video ID
- Fetch transcript using `youtube-transcript-api`
- Split transcript text into smaller chunks
- Generate embeddings for transcript chunks
- Store embeddings in a FAISS vector store
- Retrieve relevant transcript context based on user questions
- Generate answers using an LLM-powered RAG chain
- Interactive chatbot UI built with Streamlit
- Chat history using Streamlit session state
- Human and AI avatars in chat messages

## Tech Stack

- Python
- Streamlit
- LangChain
- OpenAI

## Project Structure

```bash
youtube-rag-chatbot/
│
├── app.py
├── requirements.txt
├── .env
└── README.md
```

## How It Works

1. User enters a YouTube video URL.
2. The app extracts the video ID from the URL.
3. The transcript is fetched using the YouTube Transcript API.
4. The transcript is split into smaller chunks.
5. Embeddings are created for each chunk.
6. The chunks are stored in a FAISS vector store.
7. A retriever fetches the most relevant chunks based on the user’s question.
8. LangChain sends the retrieved context and user question to the LLM.
9. The answer is displayed inside the Streamlit chat interface.

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/youtube-rag-chatbot.git
cd youtube-rag-chatbot
```

Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

For Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file in the root directory and add your OpenAI API key:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

## Running the App

Run the Streamlit app:

```bash
streamlit run app.py
```

Or use:

```bash
python -m streamlit run app.py
```

The second command is useful when you want to make sure Streamlit runs from the same Python environment where your packages are installed.

## Example Usage

1. Open the app in your browser.
2. Paste a YouTube video URL.
3. Click the load button.
4. Wait for the transcript to be processed.
5. Start asking questions about the video.

## Requirements

Example `requirements.txt`:

```txt
streamlit
langchain
langchain-openai
langchain-community
youtube-transcript-api
faiss-cpu
python-dotenv
```

## Notes

- The app currently works with YouTube videos that have transcripts available.
- Some videos may have transcripts disabled.
- The quality of answers depends on the transcript quality and the retrieved context.
- This project is built for learning and demonstration purposes.
