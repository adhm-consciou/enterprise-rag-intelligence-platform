from ingestion.document_loader import load_pdf

pdf_path = r"C:\Users\uniar\enterprise-rag-intelligence-platform\data\raw\2410.12837v1.pdf"

documents = load_pdf(pdf_path)

print(f"Number of pages: {len(documents)}")

for document in documents[:2]:
    print("\n--- PAGE ---")
    print(document.page_content[:1000])