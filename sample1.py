#!/usr/bin/env python
import os
from pathlib import Path

from huggingface_hub import hf_hub_download
from llama_cpp import Llama

# -----------------------------
# LangChain Updated Imports (NO WARNINGS)
# -----------------------------
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.language_models.llms import LLM
from langchain_core.prompts import ChatPromptTemplate

from typing import Optional, List, Any

import pandas as pd

excel_data = {}

excel_path = Path("docs/exceldata")

for excel_file in excel_path.glob("*.xlsx"):
    print(f"Loading Excel: {excel_file}")

    df = pd.read_excel(excel_file)
    excel_data[excel_file.stem.lower()] = df

print("Loaded Excel files:", list(excel_data.keys()))

# -----------------------------
# SMART FILE SELECTION
# -----------------------------
def detect_excel_file(query):
    query_lower = query.lower()

    for name in excel_data.keys():
        if name in query_lower:
            return name

    return None  # don't default blindly

# -----------------------------
# 1. CONFIG
# -----------------------------
REPO_ID = "mistralai/Ministral-3-3B-Instruct-2512-GGUF"
GGUF_FILENAME = "Ministral-3-3B-Instruct-2512-Q4_K_M.gguf"

PDF_PATH = "docs/my_document.pdf"
CHROMA_DIR = "chroma_db"

# -----------------------------
# 2. DOWNLOAD MODEL
# -----------------------------
print("Downloading model...")
model_path = hf_hub_download(REPO_ID, GGUF_FILENAME)

# -----------------------------
# 3. LOAD MODEL (LLAMA-CPP)
# -----------------------------
print("Loading LLM...")
llm = Llama(
    model_path=model_path,
    n_ctx=2048,            # reduce from 4096
    n_threads=os.cpu_count(),
    n_gpu_layers=20,       # 🔥 if you have GPU (VERY IMPORTANT)
    chat_format="mistral-instruct",
)

# -----------------------------
# 4. LOAD DOCUMENTS
# -----------------------------
from pathlib import Path
import pandas as pd
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

docs = []
docs_path = Path("docs")

# -----------------------------
# Load PDFs
# -----------------------------
pdf_path = Path("docs/pdfdata")

for pdf_file in pdf_path.glob("*.pdf"):
    print(f"Loading PDF: {pdf_file}")
    loader = PyPDFLoader(str(pdf_file))
    docs.extend(loader.load())

# -----------------------------
# Load Excel Files
# -----------------------------
for excel_file in docs_path.glob("*.xlsx"):
    print(f"Loading Excel: {excel_file}")

    df = pd.read_excel(excel_file, sheet_name=None)

    for sheet_name, sheet_df in df.items():
        table_info = f"This table contains columns: {', '.join(sheet_df.columns)}."

        for i, row in sheet_df.iterrows():
            row_text = f"""
{table_info}
Row data:
{', '.join([f'{col} = {row[col]}' for col in sheet_df.columns])}.
"""

            docs.append(
                Document(
                    page_content=row_text,
                    metadata={
                        "source": excel_file.name,
                        "sheet": sheet_name,
                        "row": i
                    }
                )
            )

# -----------------------------
# Load Text Files
# -----------------------------
from langchain_community.document_loaders import TextLoader

text_path = Path("docs/textdata")

for txt_file in text_path.glob("*.txt"):
    loader = TextLoader(str(txt_file))
    loaded_docs = loader.load()
    for idx, doc in enumerate(loaded_docs):
        doc.metadata["source"] = txt_file.name
        doc.metadata["id"] = f"{txt_file.stem}_{idx}"
    docs.extend(loaded_docs)

# -----------------------------
# Load CSV Files
# -----------------------------
csv_path = Path("docs/csvdata")

for csv_file in csv_path.glob("*.csv"):
    df = pd.read_csv(csv_file)

    for i, row in df.iterrows():
        row_text = ", ".join([f"{col}={row[col]}" for col in df.columns])
        docs.append(Document(
            page_content=row_text,
            metadata={
                "source": csv_file.name,
                "id": f"{csv_file.stem}_{i}",
                "row": i
            }
        ))

print(f"Total documents loaded: {len(docs)}")

# -----------------------------
# 5. SPLIT TEXT
# -----------------------------


splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,          # bigger chunks → fewer calls → faster
    chunk_overlap=100,
    separators=[
        "\n\n",  # paragraph
        "\n",    # line
        ". ",    # sentence
        " ",     # word
    ]
)
chunks = splitter.split_documents(docs)

# Add unique IDs to each chunk
for idx, chunk in enumerate(chunks):
    if "id" not in chunk.metadata:
        chunk.metadata["id"] = f"chunk_{idx}"
    else:
        chunk.metadata["id"] = f"{chunk.metadata['id']}_chunk_{idx}"

# -----------------------------
# 6. EMBEDDINGS + CHROMA
# -----------------------------
print("Loading embeddings...")
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-large-en-v1.5"
)

if os.path.exists(CHROMA_DIR):
    db = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings
    )
else:
    # Extract IDs from metadata for Chroma
    ids = [chunk.metadata.get("id", f"doc_{idx}") for idx, chunk in enumerate(chunks)]
    
    db = Chroma.from_documents(
        chunks,
        embeddings,
        ids=ids,
        persist_directory=CHROMA_DIR
    )
    db.persist()

retriever = db.as_retriever(search_kwargs={"k": 5})

from sentence_transformers import CrossEncoder

# Load reranker model
reranker = CrossEncoder("BAAI/bge-reranker-large")

# Reranking function

def rerank_documents(query, docs, top_k=3):
    pairs = [(query, doc.page_content) for doc in docs]
    scores = reranker.predict(pairs)

    scored_docs = list(zip(docs, scores))
    scored_docs.sort(key=lambda x: x[1], reverse=True)

    return [doc for doc, _ in scored_docs[:top_k]]


class RerankRetriever:
    def __init__(self, base_retriever, top_k=3):
        self.base_retriever = base_retriever
        self.top_k = top_k

    def get_relevant_documents(self, query):
        docs = self.base_retriever.get_relevant_documents(query)
        return rerank_documents(query, docs, top_k=self.top_k)


reranked_retriever = RerankRetriever(retriever, top_k=3)

# Smarter Column Detection

def find_relevant_column(df, query):
    query_lower = query.lower()

    for col in df.columns:
        if col.lower() in query_lower:
            return col

    return df.select_dtypes(include='number').columns[0]

# Excel Query Handler (Real Search)

def handle_excel_query(query):
    query_lower = query.lower()

    for file_name, df in excel_data.items():

        # Find name
        for col in df.columns:
            if df[col].dtype == object:
                match = df[df[col].astype(str).str.lower().str.contains(query_lower)]

                if not match.empty:
                    return f"[{file_name}]\n{match.to_string(index=False)}"

    return "No matching data found."

# Smart Excel Query (Column-Aware Search)

def smart_excel_query(query):
    query_lower = query.lower()

    for file_name, df in excel_data.items():

        # Find name
        for col in df.columns:
            if df[col].dtype == object:
                match = df[df[col].astype(str).str.lower().str.contains(query_lower)]

                if not match.empty:
                    return f"[{file_name}]\n{match.to_string(index=False)}"

    return "No matching data found."

# Excel Query Detection (Multi-Excel Aware)

def is_excel_query(query):
    query_lower = query.lower()

    excel_keywords = [
        "marks", "sem", "semester",
        "score", "grade",
        "average", "sum", "max", "min"
    ]

    # If strong Excel intent → Excel
    if any(word in query_lower for word in excel_keywords):
        return True

    return False

# PDF/RAG Query Detection

def is_rag_query(query):
    query_lower = query.lower()

    rag_keywords = [
        "what is", "define", "explain",
        "concept", "meaning"
    ]

    return any(word in query_lower for word in rag_keywords)

# Keyword-Based Smart Router (Excel Prioritized)

def route_query(query):
    query_lower = query.lower()

    # Excel keywords - ALWAYS prioritize data queries
    excel_keywords = ["marks", "result", "score", "student", "sem", "grade", "highest", "lowest"]
    
    if any(word in query_lower for word in excel_keywords):
        return "excel"

    # RAG keywords - only if no Excel keywords found
    if any(word in query_lower for word in ["what is", "explain", "define", "how"]):
        return "rag"

    return "rag"

# -----------------------------
# 7. WRAP LLAMA FOR LANGCHAIN
# -----------------------------
from langchain_core.language_models.llms import LLM
from typing import Optional, List, Any
from pydantic import Field


class LlamaCppLangChain(LLM):
    llama: Any = Field(...)

    @property
    def _llm_type(self) -> str:
        return "llama_cpp"

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> str:
        messages = [
            {"role": "system", "content": "Answer ONLY from the provided context."},
            {"role": "user", "content": prompt},
        ]

        output = self.llama.create_chat_completion(
            messages=messages,
            max_tokens=512,
            temperature=0.2,
        )

        return output["choices"][0]["message"]["content"]

lc_llm = LlamaCppLangChain(llama=llm)

# -----------------------------
# 8. BUILD RAG (NEW LCEL WAY)
# -----------------------------

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a strict assistant.

Answer ONLY from the provided context.

Rules:
- Do NOT explain beyond context
- Do NOT guess
- If not found → say "Not found in documents"

Context:
{context}
"""),
    ("human", "{input}")
])

question_answer_chain = create_stuff_documents_chain(
    lc_llm,
    prompt
)

qa = create_retrieval_chain(
    retriever,
    question_answer_chain
)

# -----------------------------
# 9. CHAT LOOP (SAFE VERSION)
# -----------------------------
print("\n✅ RAG Ready!\n")

while True:
    try:
        query = input("Question: ").strip()
    except EOFError:
        print("\nExiting...")
        break

    if query.lower() in ["exit", "quit"]:
        break

    if not query:
        continue

    query = query + " (if this is about tabular data, answer precisely from rows)"

    try:
        # Decide route using LLM
        route = route_query(query)
        
        if route == "excel":
            print("👉 Using Excel Engine")

            answer = handle_excel_query(query)

            # 🔴 IMPORTANT: DO NOT send to LLM
            print("\nAnswer:\n", answer)

            continue  # 🔥 STOP here (very important)

        else:
            print("👉 Using RAG Engine")

            docs = retriever.invoke(query)
            docs = rerank_documents(query, docs, top_k=3)

            context = "\n\n".join([doc.page_content for doc in docs])

            answer = lc_llm.invoke(f"""
Answer ONLY from this context:

{context}

Question: {query}
""")

            print("\nAnswer:\n", answer)

    except Exception as e:
        print("\nError:", str(e))

    print("\n" + "-" * 50 + "\n")