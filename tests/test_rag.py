from rag.rag_pipeline import RAGPipeline


def test_rag_pipeline_returns_answer():
    pipeline = RAGPipeline()
    answer = pipeline.generate_answer("Tell me about Python experience.")

    assert "Python" in answer
    assert "experience" in answer.lower()
