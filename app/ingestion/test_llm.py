from llm import create_llm


llm = create_llm()

prompt = "What is Retrieval-Augmented Generation?"

response = llm(prompt, max_new_tokens=100)

print("Question:", prompt)
print("\nAnswer:", response[0]["generated_text"])