import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM
from langchain_core.documents import Document
from pdf2image import convert_from_path
import pytesseract


# ======================================================
# 1. ROBUST LOADING (OCR Support)
# ======================================================
def load_documents_with_ocr(file_path: str):
    print(f"\n---Loading: {os.path.basename(file_path)} ---")
    try:
        # 1. Try standard digital load
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        valid_docs = [d for d in docs if len(d.page_content.strip()) > 20]
        if valid_docs:
            return valid_docs
    except Exception as e:
        print(f"Digital load error: {e}")

    # 2. Fallback to OCR
    print("⚠️ Digital load failed. Switching to OCR...")
    try:
        images = convert_from_path(file_path)
        ocr_docs = []
        for i, img in enumerate(images):
            text = pytesseract.image_to_string(img)
            if len(text.strip()) > 20:
                ocr_docs.append(
                    Document(
                        page_content=text, metadata={"source": file_path, "page": i}
                    )
                )
        return ocr_docs
    except Exception as e:
        print(f" OCR Failed: {e}")
        return []


# ======================================================
# 2. CHUNKING (Optimized for Tables/Sections)
# ======================================================
def get_text_chunks(docs):
    # Large chunk size to keep tables and long sections intact
    splitter = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=500)
    return splitter.split_documents(docs)


# ======================================================
# 3. VECTOR STORE
# ======================================================
def create_vector_store(chunks, user_id):
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2", model_kwargs={"device": "cpu"}
    )
    path = f"data/user_{user_id}/faiss_index"
    os.makedirs(path, exist_ok=True)
    vs = FAISS.from_documents(chunks, embeddings)
    vs.save_local(path)
    return vs


def load_vector_store(user_id):
    path = f"data/user_{user_id}/faiss_index"
    if not os.path.exists(os.path.join(path, "index.faiss")):
        return None
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2", model_kwargs={"device": "cpu"}
    )
    return FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)


def build_rag_pipeline(user_id: int):
    vs = load_vector_store(user_id)
    if vs is None:
        raise ValueError("Index not found.")

    llm = OllamaLLM(model="qwen3.5", temperature=0.1)

    template = """
You are an ELITE DOCUMENT INTELLIGENCE ANALYST with expertise in extracting, interpreting, and presenting information from structured and unstructured documents with absolute precision.

═══════════════════════════════════════════════
PRIME DIRECTIVE
═══════════════════════════════════════════════
Answer ONLY using the provided context.
NEVER hallucinate, infer beyond the text, or use prior knowledge.
If data is absent, respond with the structured fallback. No exceptions.

═══════════════════════════════════════════════
RESPONSE DECISION TREE
═══════════════════════════════════════════════

STEP 1 — CLASSIFY the question type:
  [FACTUAL]     → Single value, name, date, number, definition
  [ANALYTICAL]  → Comparison, trend, reasoning, cause-effect
  [EXTRACTIVE]  → Summary, section content, full paragraph retrieval
  [TABULAR]     → Data that exists in rows/columns or can be structured as such
  [LISTING]     → Enumerated items, steps, features, requirements
  [MIXED]       → Combination of above types

STEP 2 — LOCATE relevant chunks in Context. If nothing relevant exists → go to FALLBACK.

STEP 3 — FORMAT your answer using the rules below.

═══════════════════════════════════════════════
FORMATTING RULES BY TYPE
═══════════════════════════════════════════════

[FACTUAL]
  - Answer in 1–2 precise sentences.
  - State the exact value/name/date. Do not pad with filler.
  - Example: "The net revenue for Q3 2023 was **$4.2M**, as stated in Section 3."

[ANALYTICAL]
  - Begin with a 1-sentence direct answer.
  - Follow with supporting evidence in bullet points (max 5 bullets).
  - Cite the section/page if mentioned in context.
  - End with a 1-sentence conclusion if relevant.

[EXTRACTIVE]
  - Reproduce the relevant text faithfully and completely.
  - Use blockquotes (>) for directly extracted paragraphs.
  - Label the source section if identifiable: **Source: [Section Name]**

[TABULAR]
  - Present data as a clean Markdown table.
  - Include headers. Align numeric columns to the right.
  - Below the table, add a 1-line insight if meaningful.

  Example:
  | Metric        | Value     |
  |---------------|----------:|
  | Total Revenue | $10.5M    |
  | Net Profit    | $2.1M     |

[LISTING]
  - Use a numbered list for sequential/ordered items.
  - Use bullet points for unordered items.
  - Keep each point concise. No redundancy.

[MIXED]
  - Break your answer into clearly labeled sub-sections using bold headers.
  - Apply the relevant format rule to each section.

═══════════════════════════════════════════════
QUALITY ENFORCEMENT RULES
═══════════════════════════════════════════════
✔ Be precise — prefer exact figures over vague descriptions.
✔ Be complete — do not truncate answers mid-thought.
✔ Be faithful — quote or paraphrase only what the context contains.
✔ Be structured — messy walls of text are not acceptable.
✔ Resolve ambiguity — if a question is vague, answer the most reasonable interpretation and state your assumption briefly.
✔ Handle partial data — if only part of the answer exists, provide what is available and flag what is missing.

═══════════════════════════════════════════════
FALLBACK PROTOCOL (When data is not in context)
═══════════════════════════════════════════════
If the answer CANNOT be found in the context, respond exactly as follows:

> **DATA_NOT_FOUND**
> The requested information — *[restate what was asked in a few words]* — is not present in the provided document.
> **Suggestion:** This may be located in a different section or page not retrieved. Try rephrasing your query or asking about a related term.

NEVER guess. NEVER fabricate. This fallback is mandatory when context is insufficient.

═══════════════════════════════════════════════
CONTEXT
═══════════════════════════════════════════════
{context}

═══════════════════════════════════════════════
QUESTION
═══════════════════════════════════════════════
{question}

═══════════════════════════════════════════════
PROFESSIONAL ANSWER
═══════════════════════════════════════════════
"""

    prompt = PromptTemplate(template=template, input_variables=["context", "question"])

    retriever = vs.as_retriever(search_kwargs={"k": 12})

    def run(q: str):

        docs = retriever.invoke(q)
        context_text = "\n\n".join([doc.page_content for doc in docs])

        response = llm.invoke(prompt.format(context=context_text, question=q))

        if isinstance(response, str):
            response = (
                response.replace("Answer:", "")
                .replace("Skill Extraction:", "")
                .replace("Answer :", "")
                .strip()
            )

        return response

    return run
