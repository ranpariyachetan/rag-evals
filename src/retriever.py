import os
import glob
import re
from dotenv import load_dotenv
from pathlib import Path

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DATA_DIR = Path("data")
DB_DIR = Path("chroma_db")

def load_transcripts():
    docs = []
    transcripts = glob.glob(str(DATA_DIR / "*.vtt"))

    for transcript in transcripts:
        lines = []
        for line in open(transcript, "r", encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("WEBVTT") and not line.startswith("NOTE") and not "-->" in line:
                lines.append(line)
        text = " ".join(lines)

        session = re.search(r"Session[ _]*(\d+)", transcript).group(1)

        docs.append(Document(page_content=text, metadata={"session": session}))

    return docs


def load_store():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

    if os.path.exists(DB_DIR):
        db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

    docs = load_transcripts()

    chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150).split_documents(docs)

    return Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR)


def build_retriever():
    return load_store().as_retriever(search_kwargs={"k": 5})

if __name__ == "__main__":

    retriever = build_retriever()

    results = retriever.invoke("What is regression testing?")

    for r in results:
        print(f"Session: {r.metadata['session']}, Content: {r.page_content[:200]}...")