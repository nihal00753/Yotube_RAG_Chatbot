
import os
import re
import streamlit as st
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
    CouldNotRetrieveTranscript,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")

st.set_page_config(page_title="YouTube RAG Chatbot", page_icon="🎥")
st.title("🎥 YouTube Video Q&A (RAG)")
st.caption("Paste a YouTube link, then ask questions about what's said in the video.")

if not api_key:
    st.error(
        "OPENROUTER_API_KEY not found. Create a `.env` file next to app.py "
        "with:\n\nOPENROUTER_API_KEY=your_key_here"
    )
    st.stop()


def get_video_id(url: str):
    """Pull the 11-character video id out of any common YouTube URL format."""
    match = re.search(r"(?:v=|youtu\.be/)([a-zA-Z0-9_-]{11})", url)
    return match.group(1) if match else None


with st.sidebar:
    st.subheader("How this works")
    st.markdown(
        "1. Load transcript\n"
        "2. Split into chunks\n"
        "3. Embed + store in FAISS\n"
        "4. Retrieve + ask the LLM"
    )

# ---------- Session state ----------
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "video_id" not in st.session_state:
    st.session_state.video_id = None

# ---------- Step 1: get the video and build the index ----------
video_url = st.text_input("YouTube video URL")

if st.button("Process Video", type="primary"):
    if not video_url:
        st.error("Paste a YouTube URL first.")
    else:
        video_id = get_video_id(video_url)
        if not video_id:
            st.error("Couldn't find a video ID in that URL. Check the link.")
        else:
            transcript_text = None
            with st.spinner("Step 1/3: Fetching transcript..."):
                try:
                    ytt_api = YouTubeTranscriptApi()
                    fetched_transcript = ytt_api.fetch(video_id)
                    transcript_text = " ".join(
                        snippet.text for snippet in fetched_transcript
                    )
                except NoTranscriptFound:
                    st.error(
                        "No English transcript is available for this video "
                        "(it may only have captions in another language)."
                    )
                except VideoUnavailable:
                    st.error("This video is unavailable, private, or the link is wrong.")
                except (TranscriptsDisabled, CouldNotRetrieveTranscript) as e:
                    st.error(
                        "Transcript fetch failed. Two common reasons:\n\n"
                        "1. Captions really are disabled for this video.\n"
                        "2. YouTube is rate-limiting/blocking requests from this "
                        "network (very common on cloud servers, college Wi-Fi, "
                        "and after repeated requests) — this is **not** about "
                        "your code being wrong.\n\n"
                        "Try a different video to confirm which case it is, wait "
                        "a bit and retry, or run this from a different network.\n\n"
                        f"Raw error: {e}"
                    )
                except Exception as e:
                    st.error(f"Unexpected error fetching transcript: {e}")

            if transcript_text:
                with st.spinner("Step 2/3: Splitting into chunks..."):
                    splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1000, chunk_overlap=200
                    )
                    chunks = splitter.create_documents([transcript_text])

                with st.spinner("Step 3/3: Creating embeddings + vector store..."):
                    embeddings = HuggingFaceEmbeddings(
                        model_name="sentence-transformers/all-MiniLM-L6-v2"
                    )
                    st.session_state.vector_store = FAISS.from_documents(
                        chunks, embeddings
                    )
                    st.session_state.video_id = video_id

                st.success(f"Done! Indexed {len(chunks)} chunks from the video.")

# ---------- Preview the video once it's processed ----------
if st.session_state.video_id:
    st.video(f"https://www.youtube.com/watch?v={st.session_state.video_id}")

# ---------- Step 2: ask questions (retrieve + generate) ----------
if st.session_state.vector_store:
    st.divider()
    question = st.text_input("Ask a question about the video")

    if question:
        with st.spinner("Thinking..."):
            retriever = st.session_state.vector_store.as_retriever(
                search_kwargs={"k": 4}
            )
            retrieved_docs = retriever.invoke(question)
            context = "\n\n".join(doc.page_content for doc in retrieved_docs)

            prompt = PromptTemplate(
                template="""You are a helpful assistant. Answer ONLY using the
video transcript context below. If the answer isn't in the context, say
you don't know instead of guessing.

Context:
{context}

Question: {question}
Answer:""",
                input_variables=["context", "question"],
            )

            llm = ChatOpenAI(
                model="openrouter/free",
                api_key=api_key,
                base_url="https://openrouter.ai/api/v1",
                temperature=0.2,
            )

            chain = prompt | llm | StrOutputParser()
            answer = chain.invoke({"context": context, "question": question})

            st.markdown("### Answer")
            st.write(answer)

            with st.expander("Retrieved chunks (what the model actually saw)"):
                for i, doc in enumerate(retrieved_docs, 1):
                    st.markdown(f"**Chunk {i}**")
                    st.write(doc.page_content)
else:
    st.info("Process a video above to start asking questions.")