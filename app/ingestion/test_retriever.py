from document_loader import load_pdf
from chunker import chunk_documents
from embeddings import create_embeddings
from vector_store import create_vector_store
from retriever import retrieve_chunks


pdf_path = r"C:\Users\uniar\enterprise-rag-intelligence-platform\data\raw\2410.12837v1.pdf"

documents = load_pdf(pdf_path)

chunks = chunk_documents(documents)

embeddings = create_embeddings()

index, vectors = create_vector_store(embeddings, chunks)


query = "What are the challenges of RAG models?"

results = retrieve_chunks(
    query,
    embeddings,
    index,
    chunks,
    top_k=3
)


print(f"Query: {query}")
print(f"\nRetrieved chunks: {len(results)}")

for i, chunk in enumerate(results):
    print(f"\n--- RESULT {i + 1} ---")
    print(chunk.page_content[:1000])