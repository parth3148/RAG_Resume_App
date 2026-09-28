from embeddings.embedding_service import EmbeddingService
from llm.llm_service import LLMService
from retrieval.retriever import Retriever
from vectorstore.vector_store import VectorStore


class RAGPipeline:
    def __init__(self):
        self.vector_store = VectorStore()
        self.vector_store.add_documents([
            "Python developer with 3 years of experience in backend systems.",
            "Worked with Flask, FastAPI, and SQL databases.",
            "Strong experience in data analysis and automation scripts.",
        ])
        self.retriever = Retriever(self.vector_store)
        self.embedder = EmbeddingService()
        self.llm = LLMService()

    def generate_answer(self, query: str) -> str:
        results = self.retriever.retrieve(query, top_k=2)
        documents = [r["text"] if isinstance(r, dict) else str(r) for r in results]
        context = "\n".join(documents)
        prompt = f"Question: {query}\nContext: {context}\nAnswer briefly."
        return self.llm.generate(prompt)
