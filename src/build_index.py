import os
from pathlib import Path

from rag_utils import (
    DEFAULT_FAQ_PATH,
    DEFAULT_INDEX_PATH,
    generate_embeddings,
    load_env,
    read_text_file,
    save_json,
    split_into_chunks,
)


def build_index() -> dict:
    load_env()
    faq_path = Path(os.getenv("FAQ_PATH", str(DEFAULT_FAQ_PATH)))
    index_path = Path(os.getenv("INDEX_PATH", str(DEFAULT_INDEX_PATH)))
    chunk_size = int(os.getenv("CHUNK_SIZE", "80"))
    overlap = int(os.getenv("CHUNK_OVERLAP", "20"))
    model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

    document_text = read_text_file(faq_path)
    chunks = split_into_chunks(document_text, chunk_size=chunk_size, overlap=overlap)
    embeddings, embedding_backend = generate_embeddings([chunk["text"] for chunk in chunks], model)

    items = []
    for chunk, embedding in zip(chunks, embeddings):
        items.append({
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "word_count": chunk["word_count"],
            "embedding": embedding,
        })

    index_payload = {
        "metadata": {
            "faq_path": str(faq_path),
            "index_path": str(index_path),
            "chunk_size": chunk_size,
            "chunk_overlap": overlap,
            "total_chunks": len(items),
            "embedding_model": model,
            "embedding_backend": embedding_backend,
        },
        "items": items,
    }
    save_json(index_payload, index_path)
    return index_payload


if __name__ == "__main__":
    result = build_index()
    print(f"Índice generado: {result['metadata']['total_chunks']} chunks")
    print(f"Backend de embeddings: {result['metadata']['embedding_backend']}")
    print(f"Archivo: {result['metadata']['index_path']}")
