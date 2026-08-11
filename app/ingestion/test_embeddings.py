from document_loader import load_pdf
from chunker import chunk_documents
from embeddings import create_embeddings


pdf_path = r"C:\Users\uniar\enterprise-rag-intelligence-platform\data\raw\2410.12837v1.pdf"

documents = load_pdf(pdf_path)

chunks = chunk_documents(documents)

embeddings = create_embeddings()

vector = embeddings.embed_query(chunks[0].page_content)

print(f"Number of chunks: {len(chunks)}")
print(f"Embedding dimensions: {len(vector)}")
print(f"First 10 values: {vector[:10]}")