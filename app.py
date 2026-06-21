import streamlit as st
from urllib.parse import urlparse, parse_qs
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

# Return the video ID from a standard YouTube watch URL, or None if invalid.
def extract_video_id(url: str):
  parsed_url = urlparse(url)

  if parsed_url.hostname not in ['www.youtube.com', 'youtube.com']:
    return None

  if parsed_url.path != '/watch':
    return None

  video_id = parse_qs(parsed_url.query).get('v', [None])[0]
  return video_id

# Fetch auto-generated or manual captions and return them as a single string.
def load_transcript(video_id: str):
  ytt_api = YouTubeTranscriptApi()
  transcript = ytt_api.fetch(video_id).to_raw_data()

  text = " ".join(chunk['text'] for chunk in transcript)
  return text

# Chunk the transcript, embed it, and build a similarity search retriever.
def create_retriever_from_transcript(transcript: str):
  splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

  chunks = splitter.create_documents([transcript])

  embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
  vector_store = FAISS.from_documents(chunks, embeddings)

  retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
  return retriever

# Join retrieved chunks into one context block for the LLM prompt.
def format_context(retrieved_docs: list[Document]):
  context = '\n\n'.join(doc.page_content for doc in retrieved_docs)
  return context

# Wire retriever + prompt + LLM into a chain that answers from transcript context.
def create_rag_chain(retriever: VectorStoreRetriever):
  llm = ChatOpenAI(model="gpt-4o", temperature=0.3)

  prompt = PromptTemplate(
    template="""
      You are a helpful assistant.
      Answer only from the provided transcript context.
      If the context is insufficient, just say you don't know.

      Context:
      {context}

      Question: {question}
    """,
    input_variables=['context', 'question']
  )

  # Fetch relevant context and pass the user question through in parallel
  parallel_chain = RunnableParallel({
    'context': retriever | RunnableLambda(format_context),
    'question': RunnablePassthrough()
  })

  parser = StrOutputParser()

  main_chain = parallel_chain | prompt | llm | parser

  return main_chain

# Set page metadata and render the header.
def configure_page():
  st.set_page_config(
    page_title="Youtube Chatbot",
    page_icon="🎬",
    layout="centered"
  )
  st.title("🎬 YouTube Chatbot")
  st.text("Paste a YouTube video URL and chat with its transcript.")

# App entry point: load a video transcript or run the chat UI.
def main():
  configure_page()

  # Persist RAG pipeline and chat history across Streamlit reruns
  if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

  if "messages" not in st.session_state:
    st.session_state.messages = []

  # Phase 1: no video loaded yet — show URL input
  if st.session_state.rag_chain is None:
    video_url = st.text_input("Enter Youtube video URL")

    if st.button("Load video"):
      video_id = extract_video_id(video_url)

      if not video_id:
        st.error("Please enter a valid Youtube video URL.")
      else:
        try:
          with st.spinner('Preparing chatbot...'):
            transcript = load_transcript(video_id)
            retriever = create_retriever_from_transcript(transcript)

            st.session_state.rag_chain = create_rag_chain(retriever)
            st.session_state.messages.append({
              "role": "assistant",
              "content": "Video loaded successfully. You can now ask questions about it."
            })

            st.rerun()
        except TranscriptsDisabled:
          st.error('No captions available for this video.')
        except Exception as e:
          st.error(f'Something went wrong: {e}')    
  # Phase 2: video ready — show chat history and accept questions
  else:
    st.success("Video is ready. Start chatting below.")

    for message in st.session_state.messages:
      avatar = "🧑" if message['role'] == 'user' else "🤖"

      with st.chat_message(name=message['role'], avatar=avatar):
        st.write(message['content'])

    user_question = st.chat_input('Ask a question about the video...')

    if user_question:
      # 1. Save user's question
      st.session_state.messages.append({
        "role": "user",
        "content": user_question
      })

      # 2. Show user's question immediately
      with st.chat_message(name="user", avatar="🧑"):
        st.write(user_question)

      # 3. Generate and show AI answer
      with st.chat_message(name="assistant", avatar="🤖"):
        with st.spinner("Thinking..."):
          answer = st.session_state.rag_chain.invoke(user_question)
          st.write(answer)

      # 4. Save AI answer after it has been generated
      st.session_state.messages.append({
        "role": "assistant",
        "content": answer
      })

main()