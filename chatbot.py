from rag_resume_app.retrieval.retriever import Retriever


def run_chatbot(vector_store, embedding_service):
    retriever = Retriever(vector_store, embedding_service)

    print("\nResume Chatbot ready. Ask a question about the candidates, or type 'exit' to quit.")
    while True:
        query = input("\nYou: ")
        if query.strip().lower() in ("exit", "quit", "bye"):
            print("Bot: Goodbye!")
            break

        results = retriever.retrieve(query, top_k=10)
        matches = [result for result in results if result['score'] > .6][:3]
        if not matches and results:
            matches = [result for result in results if result['score'] > .35][:3]

        if not matches:
            print("Bot: I couldn't find anything relevant to that. Try rephrasing your question.")
            continue

        first_res = results[0] if results else {}
        q_meta = first_res.get("query_metadata") or {}

        print(f"Bot: Here's what I found for '{query}':")
        if q_meta:
            print(f"  [Extracted Metadata]: {q_meta}")

        for result in matches:
            v_score = result.get('vector_score', 0.0)
            t_score = result.get('text_score', 0.0)
            print(f"  score={result['score']:.4f} (vec={v_score:.3f}, text={t_score:.3f}) file={result['metadata']['file_name']}")
            if result.get('matched_field'):
                print(f"  matched: {result['matched_field']['field']} = {result['matched_field']['value']}")
            print(f"  text: {result['text']}")
