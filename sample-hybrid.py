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

# -----------------------------
# Load CSV Files
# -----------------------------
for csv_file in docs_path.glob("*.csv"):
    print(f"Loading CSV: {csv_file}")
    
    df = pd.read_csv(csv_file)
    table_info = f"This table contains columns: {', '.join(df.columns)}."
    
    for i, row in df.iterrows():
        row_text = f"""
{table_info}
Row data:
{', '.join([f'{col} = {row[col]}' for col in df.columns])}.
"""
        docs.append(
            Document(
                page_content=row_text,
                metadata={
                    "source": csv_file.name,
                    "row": i
                }
            )
        )

# -----------------------------
# Load PPTX Files
# -----------------------------
try:
    from pptx import Presentation
except ImportError:
    print("Warning: python-pptx not installed. Skipping PPTX files.")
    Presentation = None

if Presentation:
    for pptx_file in docs_path.glob("*.pptx"):
        print(f"Loading PPTX: {pptx_file}")
        
        pres = Presentation(str(pptx_file))
        for slide_num, slide in enumerate(pres.slides, 1):
            slide_text = f"Slide {slide_num}:\n"
            
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    slide_text += shape.text + "\n"
            
            if slide_text.strip():
                docs.append(
                    Document(
                        page_content=slide_text,
                        metadata={
                            "source": pptx_file.name,
                            "slide": slide_num
                        }
                    )
                )

# -----------------------------
# Load Text Files
# -----------------------------
for txt_file in docs_path.glob("*.txt"):
    print(f"Loading TXT: {txt_file}")
    
    try:
        with open(txt_file, 'r', encoding='utf-8') as f:
            content = f.read()
            
        docs.append(
            Document(
                page_content=content,
                metadata={
                    "source": txt_file.name
                }
            )
        )
    except Exception as e:
        print(f"Error loading {txt_file}: {e}")

print(f"Total documents loaded: {len(docs)}")

# NOTE:
# Excel/CSV loaded twice for optimal performance:
# 1. As text documents → for RAG (vector search + semantic understanding)
# 2. As DataFrames → for structured queries (exact max/search calculations)
# This is intentional design: RAG needs raw text, structured engine needs tabular format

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
# STRUCTURED DATA (Excel + CSV)
# -----------------------------
import pandas as pd

excel_data = {}
csv_data = {}

# Load Excel (DataFrames)
for excel_file in docs_path.glob("*.xlsx"):
    sheets = pd.read_excel(excel_file, sheet_name=None)

    for sheet_name, df in sheets.items():
        key = f"{excel_file.stem}_{sheet_name}".lower()
        excel_data[key] = df

# Load CSV
for csv_file in docs_path.glob("*.csv"):
    df = pd.read_csv(csv_file)
    csv_data[csv_file.stem.lower()] = df

print("\n[STRUCTURED DATA LOADED]")
print(f"Excel sheets: {len(excel_data)}")
print(f"CSV files: {len(csv_data)}")

# -----------------------------
# EXCEL + CSV ENGINE
# -----------------------------
def handle_structured_query(query):
    query_lower = query.lower()

    # ---------- EXCEL ----------
    for name, df in excel_data.items():

        if not isinstance(df, pd.DataFrame):
            continue

        # MAX / HIGHEST
        if "highest" in query_lower or "max" in query_lower:
            numeric_keywords = ["mark", "score", "sem", "grade", "percentage", "average"]
            for col in df.columns:
                if any(word in col.lower() for word in numeric_keywords):
                    # Error handling: skip empty columns
                    if df[col].dropna().empty:
                        continue
                    
                    row = df.loc[df[col].idxmax()]
                    name_col = next((c for c in df.columns if "name" in c.lower()), None)

                    if name_col:
                        return f"[Excel:{name}] {row[name_col]} has highest {col} = {row[col]}"

        # SEARCH
        df_str = df.astype(str).apply(lambda x: x.str.lower())

        mask = df_str.apply(
            lambda row: any(word in " ".join(row.values) for word in query_lower.split()),
            axis=1
        )

        results = df[mask]

        if not results.empty:
            return f"[Excel:{name}]\n{results.to_string(index=False)}"

    # ---------- CSV ----------
    for name, df in csv_data.items():

        if not isinstance(df, pd.DataFrame):
            continue

        # MAX / HIGHEST (same logic as Excel)
        if "highest" in query_lower or "max" in query_lower:
            numeric_keywords = ["mark", "score", "sem", "grade", "percentage", "average"]
            for col in df.columns:
                if any(word in col.lower() for word in numeric_keywords):
                    # Error handling: skip empty columns
                    if df[col].dropna().empty:
                        continue
                    
                    row = df.loc[df[col].idxmax()]
                    name_col = next((c for c in df.columns if "name" in c.lower()), None)

                    if name_col:
                        return f"[CSV:{name}] {row[name_col]} has highest {col} = {row[col]}"

        # SEARCH
        df_str = df.astype(str).apply(lambda x: x.str.lower())

        mask = df_str.apply(
            lambda row: any(word in " ".join(row.values) for word in query_lower.split()),
            axis=1
        )

        results = df[mask]

        if not results.empty:
            return f"[CSV:{name}]\n{results.to_string(index=False)}"

    return None

# -----------------------------
# RAG ENGINE
# -----------------------------
def rag_answer(query):
    # Use reranked_retriever for better relevance (ISSUE #2 FIX)
    docs = reranked_retriever.get_relevant_documents(query)

    context = "\n\n".join([doc.page_content for doc in docs])

    return lc_llm.invoke(f"""
Answer ONLY from context.

Context:
{context}

Question: {query}
""")

# -----------------------------
# WEAK ANSWER DETECTOR
# -----------------------------
def is_weak_answer(ans):
    weak = [
        "not provided", "no data", "cannot", "not found",
        "no information", "i don't know", "unknown", "not available",
        "no such", "doesn't exist", "unavailable", "unable"
    ]
    return any(w in ans.lower() for w in weak)

# -----------------------------
# 9. FINAL HYBRID CHAT LOOP
# -----------------------------
print("\n✅ HYBRID AI READY!\n")

while True:
    try:
        query = input("Question: ").strip()
    except EOFError:
        break

    if query.lower() in ["exit", "quit"]:
        break

    if not query:
        continue

    # IMPROVEMENT 1: Query Normalization
    query_lower = query.lower().strip()
    
    try:
        # IMPROVEMENT 2: Debug Logging
        print("📌 Query:", query)
        
        print("🔍 Trying Structured Data (Excel/CSV)...")

        structured_ans = handle_structured_query(query)

        if structured_ans:
            # IMPROVEMENT 3: Engine Confidence
            print("✅ Structured match found")
            print("\nAnswer:\n", structured_ans)
            print("\n" + "-"*50 + "\n")
            continue

        # IMPROVEMENT 3: Engine Confidence
        print("⚠ Using fallback RAG (PDF/TXT/PPTX)...")

        rag = rag_answer(query)

        if is_weak_answer(rag):
            print("⚠ Weak RAG answer detected, retrying structured data...")

            structured_ans = handle_structured_query(query)

            if structured_ans:
                print("✅ Structured match found on retry")
                print("\nAnswer:\n", structured_ans)
                continue
            else:
                print("ℹ No structured data match, using RAG result")

        print("✅ RAG answer selected")
        print("\nAnswer:\n", rag)

    except Exception as e:
        print("\n❌ Error:", str(e))

    print("\n" + "-"*50 + "\n")