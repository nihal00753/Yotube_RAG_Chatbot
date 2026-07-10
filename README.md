# YouTube Video RAG Chatbot

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-red)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Store-orange)
![Status](https://img.shields.io/badge/Status-Learning%20Project-yellow)

A Retrieval-Augmented Generation (RAG) app that answers questions about any
YouTube video using only its transcript. Paste a link, ask a question, get
an answer grounded in what was actually said in the video — no hallucinated
facts from the model's training data.

**This is a learning project.** It was built while learning RAG fundamentals
LangChain course, to understand how retrieval-augmented
generation works end to end before moving on to more advanced RAG (evaluation
with RAGAS, agentic RAG with LangGraph).

## Problem this solves

LLMs can't answer questions about a specific YouTube video's content because:
- The video isn't in their training data.
- Even if it were, LLMs don't have a "search" function over long documents —
  they only see what's in the prompt.
- Pasting an entire transcript into a prompt fails once the video is long
  enough to exceed the context window, and even when it fits, is wasteful
  and slower.

RAG solves this by only pulling in the specific chunks of the transcript
relevant to the question, instead of feeding the whole transcript to the
LLM every time.

## How it works

Four stages, each a standard RAG building block:

1. **Load** - `youtube-transcript-api` fetches the video's caption track.
2. **Split** - `RecursiveCharacterTextSplitter` breaks the transcript into
   ~1000-character chunks (200-character overlap), since retrieval works
   better on small, focused pieces of text than one giant blob.
3. **Embed + Store** - each chunk is converted into a vector using a local
   HuggingFace embedding model (`all-MiniLM-L6-v2`) and stored in a FAISS
   vector index for similarity search.
4. **Retrieve + Generate** - when a question is asked, the top 4 most
   similar chunks are retrieved and passed to an LLM (via OpenRouter) along
   with the question, so the answer is grounded in the retrieved text
   instead of the model's memory.

## What I learned building this

- **Why chunking matters**: retrieval quality depends heavily on chunk size
  and overlap - too large and you retrieve noise along with the answer, too
  small and you lose context across sentence boundaries.
- **Embeddings vs. the LLM are separate concerns**: the model that finds
  relevant text (embeddings) doesn't have to be the same model that
  generates the answer (LLM) - this project uses a free local embedding
  model with a separate LLM API call.
- **Why RAG needs a retriever, not just a search**: FAISS similarity search
  returns the closest vectors by meaning, not exact keyword matches, which
  is what makes it work even when the question is phrased differently from
  the transcript.
- **Real-world API instability**: hit two breaking changes while building
  this - a LangChain import path that moved to its own package, and an
  OpenRouter free model that got retired mid-project. Learned to debug by
  reading the actual error and the library's changelog, not just re-running
  the code.
- **Where the "context is wrong" bugs actually live**: most RAG failures
  aren't the LLM being wrong, they're retrieval returning the wrong chunks.
  The debug expander showing retrieved chunks in the UI exists specifically
  because of this.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # then paste your OpenRouter key into .env
streamlit run app.py
```

Get a free key from https://openrouter.ai/keys and put it in `.env`:

```
OPENROUTER_API_KEY=your_key_here
```

## Usage

1. Paste a YouTube URL (the video must have captions, auto-generated is fine).
2. Click **Process Video** - this runs the load, split, embed, and store steps.
3. Ask a question. The retrieved transcript chunks are shown alongside the
   answer so you can see exactly what the model was given.

## Tech stack

- **Streamlit** - UI
- **LangChain** - RAG orchestration (splitter, prompt, chain)
- **FAISS** - vector similarity search
- **sentence-transformers (all-MiniLM-L6-v2)** - local embeddings, no API key needed
- **OpenRouter** (`openrouter/free`) - LLM inference, auto-routes to a
  currently-available free model instead of a hardcoded slug that can be
  retired without notice

## Known limitations (intentional, for now)

This is a first-pass learning build, so a few things are deliberately left
out rather than solved:

- No retrieval evaluation (RAGAS / LLM-as-judge) - can't yet measure if
  retrieved chunks are actually relevant.
- No chat history - every question is answered independently.
- No source attribution per claim in the answer, only the raw chunks shown.
- FAISS index is in-memory only, lost when the app restarts.
- No re-ranking of retrieved chunks beyond raw similarity score.

These map to the next stages of the RAG learning path (evaluation, then
LangGraph for agentic RAG) rather than being bugs in this version.

## If you get a transcript error even though the video has captions

`youtube-transcript-api` raises `TranscriptsDisabled` in two very different
situations that look identical from the outside:

1. Captions are actually disabled on that video.
2. YouTube is rate-limiting/blocking your network's IP - common on cloud
   servers, college/office Wi-Fi, or after several requests in a row. This
   has nothing to do with the code.

The app surfaces both possibilities in the error message. To tell them
apart: try a completely different video, and try again after a few minutes
or on a different network (e.g. mobile hotspot).
