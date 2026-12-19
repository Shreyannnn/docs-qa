import sys

from fastembed import TextEmbedding
from qdrant_client import QdrantClient

MODEL_NAME = "BAAI/bge-small-en-v1.5"
COLLECTION = "docs"

model = TextEmbedding(model_name=MODEL_NAME, cache_dir="data/models")
client = QdrantClient(path="data/qdrant")


def search(question: str, k: int = 5):
    vec = next(iter(model.query_embed(question))).tolist()
    return client.query_points(COLLECTION, query=vec, limit=k, with_payload=True).points


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "How do I declare a query parameter?"
    for rank, hit in enumerate(search(question), 1):
        p = hit.payload
        print(f"{rank}. score={hit.score:.3f}  {p['url']}")
        print(f"   {p['headings']}")
        print(f"   {p['text'][:150].replace(chr(10), ' ')}...\n")
    client.close()