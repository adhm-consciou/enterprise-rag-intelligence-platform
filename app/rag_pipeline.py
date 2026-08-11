from ingestion.document_loader import load_pdf
from ingestion.chunker import chunk_documents
from ingestion.embeddings import create_embeddings
from ingestion.vector_store import create_vector_store
from ingestion.retriever import retrieve_chunks
from ingestion.llm import create_llm


PDF_PATH = r"C:\Users\uniar\enterprise-rag-intelligence-platform\data\raw\2410.12837v1.pdf"


def create_rag_pipeline():
    # Load PDF
    documents = load_pdf(PDF_PATH)

    # Split into chunks
    chunks = chunk_documents(documents)

    # Create embeddings
    embeddings = create_embeddings()

    # Create FAISS vector store
    index, _ = create_vector_store(embeddings, chunks)

    # Create LLM
    tokenizer, model = create_llm()

    return embeddings, index, chunks, tokenizer, model


def ask_question(question, embeddings, index, chunks, tokenizer, model):
    # Retrieve relevant chunks
    results = retrieve_chunks(
        question,
        embeddings,
        index,
        chunks,
        top_k=3
    )

    # Combine retrieved text
    context = "\n\n".join(
        chunk.page_content for chunk in results
    )

    # Build prompt
    prompt = f"""Answer the question using only the context below.

Context:
{context}

Question:
{question}

Answer:
"""

    # Tokenize prompt
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    # Generate answer
    outputs = model.generate(
        **inputs,
        max_new_tokens=150
    )

    # Decode answer
    answer = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return answer