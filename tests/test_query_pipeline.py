import pytest
from rag_resume_app.vectorstore.vector_store import VectorStore


def test_vector_store_vector_and_text_search():
    vs = VectorStore()
    docs = [
        {
            "page_content": ["Yash has 5 years of experience building applications in React and Sitecore."],
            "embedding": [[0.1, 0.2, 0.3]],
            "metadata": {
                "file_name": "05+ Fullstack_Sitecore_Developer - React - Yash 2026_09.docx",
                "name": "Yash",
                "skills": ["React", "Sitecore"],
                "experience": {"years": 5, "technology": "React"}
            }
        },
        {
            "page_content": ["Jaydeep is a senior developer with 6 years experience in Sitecore."],
            "embedding": [[0.3, 0.2, 0.1]],
            "metadata": {
                "file_name": "06+ Software Developer - Sitecore Jaydeep K 2026_07.docx",
                "name": "Jaydeep K",
                "skills": ["Sitecore"],
                "experience": {"years": 6, "technology": "Sitecore"}
            }
        }
    ]
    vs.add_documents(docs)

    # Vector search
    v_results = vs.vector_search(query_vector=[0.1, 0.2, 0.3])
    assert len(v_results) == 2
    assert v_results[0]["metadata"]["name"] == "Yash"

    # Text search
    query_meta = {"skills": ["React"], "experience": {"years": 5, "technology": "React"}, "name": None}
    t_results = vs.text_search(query_text="5 years experience React", query_metadata=query_meta)
    assert len(t_results) == 2
    assert t_results[0]["metadata"]["name"] == "Yash"
    assert t_results[0]["matched_field"]["field"] == "experience"

    # Hybrid search
    h_results = vs.search(
        query_vector=[0.1, 0.2, 0.3],
        top_k=2,
        query_text="Who has 5 years experience in React?",
        query_metadata=query_meta
    )
    assert len(h_results) == 2
    assert h_results[0]["metadata"]["name"] == "Yash"
    assert "vector_score" in h_results[0]
    assert "text_score" in h_results[0]
    assert h_results[0]["matched_field"] is not None


def test_higher_experience_priority():
    vs = VectorStore()
    docs = [
        {
            "page_content": ["Uttam has 4 years of experience in Kentico."],
            "embedding": [[0.2, 0.2, 0.2]],
            "metadata": {
                "file_name": "04+ Software Developer - Kentico Uttam.docx",
                "name": "Uttam",
                "skills": ["Kentico"],
                "experience": {"years": 4, "technology": "Kentico"}
            }
        },
        {
            "page_content": ["Venu is a lead developer with 12 years of experience in Kentico."],
            "embedding": [[0.2, 0.2, 0.2]],
            "metadata": {
                "file_name": "12+ Software Developer - Kentico Venu.docx",
                "name": "Venu",
                "skills": ["Kentico"],
                "experience": {"years": 12, "technology": "Kentico"}
            }
        },
        {
            "page_content": ["Meet has 7 years experience in Kentico."],
            "embedding": [[0.2, 0.2, 0.2]],
            "metadata": {
                "file_name": "07+ Software Developer - Kentico Meet.docx",
                "name": "Meet",
                "skills": ["Kentico"],
                "experience": {"years": 7, "technology": "Kentico"}
            }
        },
        {
            "page_content": ["Junior has 2 years experience in Kentico."],
            "embedding": [[0.2, 0.2, 0.2]],
            "metadata": {
                "file_name": "02+ Software Developer - Kentico Junior.docx",
                "name": "Junior",
                "skills": ["Kentico"],
                "experience": {"years": 2, "technology": "Kentico"}
            }
        },
        {
            "page_content": ["Senior SFDC developer with 15 years experience."],
            "embedding": [[0.2, 0.2, 0.2]],
            "metadata": {
                "file_name": "15+ Software Developer - SFDC.docx",
                "name": "Other",
                "skills": ["SFDC"],
                "experience": {"years": 15, "technology": "SFDC"}
            }
        }
    ]
    vs.add_documents(docs)

    query_meta = {
        "skills": ["Kentico"],
        "experience": {"years": 4, "technology": "Kentico", "prefer_higher": True},
        "name": None
    }

    results = vs.search(
        query_vector=[0.2, 0.2, 0.2],
        top_k=5,
        query_text="Find candidates with 4 years experience in Kentico",
        query_metadata=query_meta
    )

    # 1. Exact match candidate (Uttam: 4 yrs) ranks #1
    assert results[0]["metadata"]["name"] == "Uttam"
    assert results[0]["score"] > 1.6

    # 2. Near & higher candidate (Meet: 7 yrs) ranks #2
    assert results[1]["metadata"]["name"] == "Meet"
    assert results[1]["score"] > 1.0
    assert results[0]["score"] > results[1]["score"]

    # 3. Lower experience (2 yrs < 4 yrs) gets penalized score < 0.6
    junior_res = next(r for r in results if r["metadata"]["name"] == "Junior")
    assert junior_res["score"] < 0.6

    # 4. Overqualified candidates too far from requested experience (12 yrs >> 4 yrs) get penalized
    venu_res = next(r for r in results if r["metadata"]["name"] == "Venu")
    assert venu_res["score"] < 0.6

    # 5. Unmatched technology (SFDC) does not qualify
    sfdc_res = next(r for r in results if r["metadata"]["name"] == "Other")
    assert sfdc_res["score"] < 0.6


def test_experience_fallback_near_higher_when_no_exact_match():
    """
    When no candidate has the exact number of years (e.g. 5 yrs requested),
    retrieve near to mentioned which is mostly higher (Meet: 7 yrs) over lower (Uttam: 4 yrs).
    """
    vs = VectorStore()
    docs = [
        {
            "page_content": ["Uttam has 4 years of experience in Kentico."],
            "embedding": [[0.2, 0.2, 0.2]],
            "metadata": {
                "file_name": "04+ Software Developer - Kentico Uttam.docx",
                "name": "Uttam",
                "skills": ["Kentico"],
                "experience": {"years": 4, "technology": "Kentico"}
            }
        },
        {
            "page_content": ["Meet has 7 years experience in Kentico."],
            "embedding": [[0.2, 0.2, 0.2]],
            "metadata": {
                "file_name": "07+ Software Developer - Kentico Meet.docx",
                "name": "Meet",
                "skills": ["Kentico"],
                "experience": {"years": 7, "technology": "Kentico"}
            }
        },
        {
            "page_content": ["Venu is a lead developer with 12 years of experience in Kentico."],
            "embedding": [[0.2, 0.2, 0.2]],
            "metadata": {
                "file_name": "12+ Software Developer - Kentico Venu.docx",
                "name": "Venu",
                "skills": ["Kentico"],
                "experience": {"years": 12, "technology": "Kentico"}
            }
        }
    ]
    vs.add_documents(docs)

    query_meta = {
        "skills": ["Kentico"],
        "experience": {"years": 5, "technology": "Kentico", "prefer_higher": True},
        "name": None
    }

    results = vs.search(
        query_vector=[0.2, 0.2, 0.2],
        top_k=3,
        query_text="Find Kentico developer with 5 years experience",
        query_metadata=query_meta
    )

    # Meet (7 yrs, +2 higher) should rank #1 ahead of Uttam (4 yrs, -1 lower)
    assert results[0]["metadata"]["name"] == "Meet"
    assert results[1]["metadata"]["name"] == "Uttam"
    assert results[0]["score"] > results[1]["score"]

    # Venu (12 yrs, +7 far higher) ranks lowest
    assert results[2]["metadata"]["name"] == "Venu"
    assert results[2]["score"] < 0.6


