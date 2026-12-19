import json
from pathlib import Path

from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

CHUNKS = Path("data/chunks.jsonl")
MODEL_NAME = "BAAI/bge-small-en-v1.5"
COLLECTION = "docs"
BATCH = 128


def main():
    chunks = [json.loads(line) for line in CHUNKS.open(encoding="utf-8")]
    print(f"Loaded {len(chunks)} chunks")

    # cache_dir keeps the downloaded model on D (the default is a temp folder on C)
    model = TextEmbedding(model_name=MODEL_NAME, cache_dir="data/models")
    client = QdrantClient(path="data/qdrant")

    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
    )

    for start in range(0, len(chunks), BATCH):
        batch = chunks[start:start + BATCH]
        vectors = list(model.passage_embed([c["text"] for c in batch]))
        client.upsert(
            COLLECTION,
            points=[
                models.PointStruct(id=start + k, vector=v.tolist(), payload=c)
                for k, (v, c) in enumerate(zip(vectors, batch))
            ],
        )
        print(f"indexed {min(start + BATCH, len(chunks))}/{len(chunks)}")

    print("done:", client.count(COLLECTION).count, "vectors")
    client.close()

if __name__ == "__main__":
    main()
