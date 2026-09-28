from sentence_transformers import SentenceTransformer


QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class EmbeddingService:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def embed_query(self, text: str):
        vector = self.model.encode(QUERY_INSTRUCTION + text).tolist()
        return {"text": text, "embedding_model": self.model_name, "vector": vector}

    def embed_text(self, text: str):
        vector = self.model.encode(text).tolist()
        return {"text": text, "embedding_model": self.model_name, "vector": vector}

    def embed_document(self, document: dict):
        chunks = document["page_content"]
        vectors = self.model.encode(chunks).tolist()
        return {
            "metadata": document.get("metadata"),
            "embedding_model": self.model_name,
            "chunks": [
                {"text": chunk, "vector": vector}
                for chunk, vector in zip(chunks, vectors)
            ],
        }
