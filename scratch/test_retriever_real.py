import pickle
from rag_resume_app.retrieval.retriever import Retriever

with open("rag_resume_app/data/vector_store.pkl", "rb") as f:
    vector_store = pickle.load(f)

retriever = Retriever(vector_store)

queries = [
    "Find Kentico developer with 4 years experience",
    "Find Kentico developer with 5 years experience",
    "Find Sitecore developer with 6 years experience",
    "Find Strapi developer with 2 years experience",
]

for q in queries:
    print("\n" + "="*80)
    print(f"QUERY: {q}")
    print("="*80)
    results = retriever.retrieve(q, top_k=5)
    for idx, r in enumerate(results, 1):
        meta = r.get("metadata", {})
        cand_name = meta.get("name")
        cand_exp = meta.get("experience", {})
        cand_years = cand_exp.get("years")
        cand_tech = cand_exp.get("technology")
        score = r.get("score")
        v_score = r.get("vector_score")
        t_score = r.get("text_score")
        matched_field = r.get("matched_field")
        file_name = meta.get("file_name")
        print(f"#{idx}: Name: {cand_name:<15} | Exp: {cand_years} yrs in {cand_tech:<10} | FinalScore: {score:.4f} | VScore: {v_score:.4f} | TScore: {t_score:.4f} | Matched: {matched_field}")
