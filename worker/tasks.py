import os
import uuid

from celery import Celery
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from embed import embed

url = os.environ["REDIS_URL"]  # a worker without a broker cannot do anything: fail at start
app = Celery("ingest", broker=url, backend=url)


@app.task(name="tasks.ingest")
def ingest(text):
    """Embed `text`, upsert it into Qdrant and return the nearest stored text."""
    vec, embedder = embed(text)
    name = f"ingest_{embedder}"  # one collection per embedder: the vector sizes differ
    qdrant = QdrantClient(url=os.environ["QDRANT_URL"])
    if not qdrant.collection_exists(name):
        qdrant.create_collection(name, vectors_config=VectorParams(size=len(vec), distance=Distance.COSINE))
    qdrant.upsert(name, points=[PointStruct(id=str(uuid.uuid4()), vector=vec, payload={"text": text})], wait=True)
    hit = qdrant.query_points(name, query=vec, limit=1, with_payload=True).points[0]
    return {"embedder": embedder, "dims": len(vec), "nearest": hit.payload["text"]}
