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
for pdf_file in docs_path.glob("*.pdf"):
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

# -----------------------------
# 6. EMBEDDINGS + CHROMA
# -----------------------------
print("Loading embeddings...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

if os.path.exists(CHROMA_DIR):
    db = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings
    )
else:
    db = Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory=CHROMA_DIR
    )
    db.persist()

retriever = db.as_retriever(search_kwargs={"k": 5})

from sentence_transformers import CrossEncoder

# Load reranker model
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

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
    ("system", """You are a data assistant.

Use ONLY the provided context.

If the context contains table-like data (rows with columns), carefully extract exact values.

Do not guess.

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
        docs = retriever.invoke(query)

        # Rerank
        docs = rerank_documents(query, docs, top_k=2)

        context = "\n\n".join([doc.page_content for doc in docs])

        response = lc_llm.invoke(f"Context:\n{context}\n\nQuestion: {query}")

        print("\nAnswer:\n", response)

    except Exception as e:
        print("\nError:", str(e))

    print("\n" + "-" * 50 + "\n")