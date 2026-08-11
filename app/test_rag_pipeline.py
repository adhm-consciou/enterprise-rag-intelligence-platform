from rag_pipeline import create_rag_pipeline, ask_question


embeddings, index, chunks, tokenizer, model = create_rag_pipeline()


question = "What are the main challenges of RAG models?"


answer = ask_question(
    question,
    embeddings,
    index,
    chunks,
    tokenizer,
    model
)


print("\nQUESTION:")
print(question)

print("\nANSWER:")
print(answer)