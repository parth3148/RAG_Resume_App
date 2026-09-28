import math
from rag_resume_app.vectorstore.vector_store import calculate_experience_score, VectorStore

print("--- Testing calculate_experience_score for req_years = 4 ---")
for cand_years in [4, 5, 6, 7, 8, 3, 2, 12]:
    score, is_match = calculate_experience_score(cand_years, 4)
    print(f"cand_years={cand_years:2d} | diff={cand_years-4:+2d} | score={score:.4f} | is_match={is_match}")

print("\n--- Testing calculate_experience_score for req_years = 5 ---")
for cand_years in [5, 6, 7, 4, 8, 3, 12]:
    score, is_match = calculate_experience_score(cand_years, 5)
    print(f"cand_years={cand_years:2d} | diff={cand_years-5:+2d} | score={score:.4f} | is_match={is_match}")
