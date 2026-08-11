from langchain_huggingface import HuggingFaceEmbeddings


def create_embeddings():
    """
    Create a Hugging Face embedding model.
    """

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return embeddings