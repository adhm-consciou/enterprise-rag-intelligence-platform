from document_loader import load_pdf
from chunker import chunk_documents


pdf_path = r"C:\Users\uniar\enterprise-rag-intelligence-platform\data\raw\2410.12837v1.pdf"

documents = load_pdf(pdf_path)

chunks = chunk_documents(documents)

print(f"Original pages: {len(documents)}")
print(f"Total chunks: {len(chunks)}")

for i, chunk in enumerate(chunks[:3]):
    print(f"\n--- CHUNK {i + 1} ---")
    print(chunk.page_content[:500])