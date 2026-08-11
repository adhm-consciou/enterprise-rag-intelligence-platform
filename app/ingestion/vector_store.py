import faiss
import numpy as np


def create_vector_store(embeddings, chunks):
    """
    Create a FAISS vector store from document chunks.
    """

    vectors = embeddings.embed_documents(
        [chunk.page_content for chunk in chunks]
    )

    vectors = np.array(vectors).astype("float32")

    dimension = vectors.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(vectors)

    return index, vectors