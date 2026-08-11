from document_loader import load_pdf
from chunker import chunk_documents
from embeddings import create_embeddings
from vector_store import create_vector_store


pdf_path = r"C:\Users\uniar\enterprise-rag-intelligence-platform\data\raw\2410.12837v1.pdf"

documents = load_pdf(pdf_path)

chunks = chunk_documents(documents)

embeddings = create_embeddings()

index, vectors = create_vector_store(embeddings, chunks)

print(f"Number of chunks: {len(chunks)}")
print(f"Vector dimensions: {vectors.shape[1]}")
print(f"Vectors stored in FAISS: {index.ntotal}")