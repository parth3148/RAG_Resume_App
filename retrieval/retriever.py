from typing import Any, Dict, List, Optional


class Retriever:
    def __init__(self, vector_store, embedding_service=None, metadata_extractor=None):
        self.vector_store = vector_store
        
        if embedding_service is None:
            from rag_resume_app.embeddings import EmbeddingService
            self.embedding_service = EmbeddingService()
        else:
            self.embedding_service = embedding_service

        if metadata_extractor is None:
            from rag_resume_app.ingestion.metadata import ResumeMetadataExtractor
            self.metadata_extractor = ResumeMetadataExtractor()
        else:
            self.metadata_extractor = metadata_extractor

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Complete retrieval pipeline:
        1. Extract metadata from user query (skills, experience years/tech, name, location, etc.)
        2. Compute query embedding directly on user query
        3. Perform vector search and text search, combining results into ranked candidates
        """
        # Step 1: Extract metadata from query
        query_metadata = self.metadata_extractor.extract_from_query(query)

        # Step 2: Compute query embedding directly on user query
        query_vector = self.embedding_service.embed_query(query)["vector"]

        # Step 3: Perform text search and vector search
        return self.vector_store.search(
            query_vector=query_vector,
            top_k=top_k,
            query_text=query,
            query_metadata=query_metadata
        )

    def vector_search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Perform purely vector search."""
        query_vector = self.embedding_service.embed_query(query)["vector"]
        return self.vector_store.vector_search(query_vector=query_vector, top_k=top_k)

    def text_search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Perform purely text & metadata search."""
        query_metadata = self.metadata_extractor.extract_from_query(query)
        return self.vector_store.text_search(
            query_text=query,
            query_metadata=query_metadata,
            top_k=top_k
        )
