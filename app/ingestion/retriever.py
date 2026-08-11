import numpy as np


def retrieve_chunks(query, embeddings, index, chunks, top_k=3):
    """
    Retrieve the most relevant chunks for a user query.
    """

    query_vector = np.array(
        embeddings.embed_query(query),
        dtype="float32"
    ).reshape(1, -1)

    distances, indices = index.search(
        query_vector,
        top_k
    )

    results = []

    for index_position in indices[0]:
        results.append(chunks[index_position])

    return results