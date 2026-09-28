import math
import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

METADATA_MATCH_FIELDS = ["name", "location", "skills", "certifications", "experience"]

STOP_WORDS = {
    "hi", "hello", "hey", "the", "a", "an", "and", "or", "in", "on", "at", "to",
    "for", "of", "with", "is", "are", "was", "were", "do", "does", "did", "can",
    "could", "who", "what", "where", "which", "how", "team", "candidate", "candidates",
    "resume", "resumes", "experience", "years", "year", "work", "worked", "working",
    "job", "jobs", "show", "find", "get", "give", "tell", "me", "you", "my", "our",
    "all", "any", "some", "about", "need", "looking", "please"
}


def _match_token(term: str, text: str) -> bool:
    """Check if `term` exists as a full, distinct token/word in `text`."""
    if not term or not text:
        return False
    # Use non-alphanumeric boundary checks so tech terms like C#, .NET, UI/UX match properly
    pattern = r"(?<![a-zA-Z0-9])" + re.escape(term.lower()) + r"(?![a-zA-Z0-9])"
    return bool(re.search(pattern, text.lower()))


def calculate_experience_score(cand_years: Optional[float], req_years: Optional[float]) -> Tuple[float, bool]:
    """
    Calculate an experience match score emphasizing:
    1. Exact match on years: highest score (guaranteed top tier).
    2. Otherwise near to mentioned experience, mostly higher than mentioned.
    Returns: (exp_score, is_match)
    """
    if cand_years is None or req_years is None:
        return 0.5, False

    diff = cand_years - req_years
    if diff == 0:
        # 1. Exact matched year gets the HIGHEST priority and score
        score = 1.60
        is_match = True
        return score, is_match
    elif diff > 0:
        # 2. Mostly higher than mentioned, ordered by proximity (closer to req_years is higher)
        decay = math.exp(-0.5 * ((diff / 3.2) ** 2))
        score = max(0.25, 1.35 * decay)
        is_match = (diff <= 4.0 or score >= 0.6)
        return score, is_match
    else:
        # 3. Near but slightly lower than mentioned (only within 1 year as fallback)
        decay = math.exp(-0.5 * ((abs(diff) / 1.5) ** 2))
        score = max(0.15, 0.75 * decay)
        is_match = (abs(diff) <= 1.0)
        return score, is_match


class VectorStore:
    def __init__(self):
        self.documents = []

    def add_documents(self, docs):
        for doc in docs:
            metadata = doc.get("metadata")
            for text, vector in zip(doc["page_content"], doc["embedding"]):
                self.documents.append({"text": text, "vector": vector, "metadata": metadata})

    def _evaluate_text_match(
        self,
        doc: Dict[str, Any],
        query_metadata: Optional[Dict[str, Any]] = None,
        query_text: Optional[str] = None
    ) -> Tuple[float, Optional[Dict[str, str]]]:
        """
        Evaluate text search and metadata match for a single document chunk.
        Returns: (text_score [0.0 - 1.0], matched_field_dict)
        """
        metadata = doc.get("metadata") or {}
        chunk_text = doc.get("text", "")
        file_name = metadata.get("file_name", "")

        matched_field = None
        text_score = 0.0

        # 1. Match from structured query_metadata if provided
        if query_metadata:
            # 1.1 Candidate Name Match
            req_name = query_metadata.get("name")
            cand_name = metadata.get("name")
            if req_name and cand_name:
                req_name_clean = req_name.strip().lower()
                cand_name_clean = str(cand_name).strip().lower()
                if (
                    req_name_clean not in STOP_WORDS
                    and (_match_token(req_name_clean, cand_name_clean) or _match_token(cand_name_clean, req_name_clean))
                ):
                    matched_field = {"field": "name", "value": cand_name}
                    text_score = max(text_score, 0.95)

            # 1.2 Experience Match (Years and Technology)
            req_exp = query_metadata.get("experience") or {}
            req_years = req_exp.get("years")
            req_tech = req_exp.get("technology")
            prefer_higher = req_exp.get("prefer_higher", False)

            cand_exp = metadata.get("experience") or {}
            cand_years = cand_exp.get("years")
            cand_tech = cand_exp.get("technology")

            # Check technology match
            tech_matched = False
            target_techs = []
            if req_tech:
                target_techs.append(req_tech)
            for s in (query_metadata.get("skills") or []):
                if s not in target_techs and s.lower() not in STOP_WORDS:
                    target_techs.append(s)

            if target_techs:
                for t_tech in target_techs:
                    if cand_tech and _match_token(t_tech, cand_tech):
                        tech_matched = True
                        break
                    for skill in metadata.get("skills", []):
                        if _match_token(t_tech, str(skill)):
                            tech_matched = True
                            break
                    if tech_matched:
                        break
            else:
                tech_matched = True

            if req_years is not None:
                # Query explicitly defined experience
                exp_score, is_near_or_higher = calculate_experience_score(cand_years, req_years)
                if is_near_or_higher:
                    if tech_matched:
                        display_tech = cand_tech or (target_techs[0] if target_techs else None)
                        display_val = f"{cand_years}+ years in {display_tech}" if display_tech else f"{cand_years}+ years"
                        matched_field = {"field": "experience", "value": display_val}
                        text_score = max(text_score, exp_score)
                    else:
                        text_score = max(text_score, 0.1)
                else:
                    if tech_matched and target_techs:
                        matched_field = {"field": "skills", "value": cand_tech or target_techs[0]}
                        text_score = max(text_score, 0.3)
                    else:
                        text_score = max(text_score, 0.0)

            elif target_techs and tech_matched:
                display_tech = cand_tech or target_techs[0]
                display_val = f"{cand_years}+ years in {display_tech}" if cand_years is not None else display_tech
                matched_field = {"field": "experience", "value": display_val}
                cand_yr = cand_years if cand_years is not None else 0
                text_score = max(text_score, 0.85 + (0.02 * cand_yr))

            elif prefer_higher and cand_years is not None:
                display_val = f"{cand_years}+ years in {cand_tech}" if cand_tech else f"{cand_years}+ years"
                matched_field = {"field": "experience", "value": display_val}
                text_score = max(text_score, 0.85 + (0.03 * cand_years))

            # 1.3 Skills Match
            req_skills = query_metadata.get("skills") or []
            cand_skills = metadata.get("skills") or []
            cand_certs = metadata.get("certifications") or []

            for req_skill in req_skills:
                skill_clean = str(req_skill).strip()
                if not skill_clean or skill_clean.lower() in STOP_WORDS:
                    continue

                for cs in cand_skills:
                    if _match_token(skill_clean, str(cs)):
                        if not matched_field:
                            matched_field = {"field": "skills", "value": str(cs)}
                        text_score = max(text_score, 0.85)
                        break

                for cc in cand_certs:
                    if _match_token(skill_clean, str(cc)):
                        if not matched_field:
                            matched_field = {"field": "certifications", "value": str(cc)}
                        text_score = max(text_score, 0.85)
                        break

            # 1.4 Location Match
            req_loc = query_metadata.get("location")
            cand_loc = metadata.get("location")
            if req_loc and cand_loc and _match_token(req_loc, cand_loc):
                if not matched_field:
                    matched_field = {"field": "location", "value": cand_loc}
                text_score = max(text_score, 0.8)

        # 2. Match from raw query_text if not already matched AND query has no structured experience/tech requirement
        if not matched_field and query_text and not (query_metadata and (query_metadata.get("experience", {}).get("years") or query_metadata.get("experience", {}).get("technology"))):
            q_clean = query_text.strip()
            q_lower = q_clean.lower()
            if q_lower not in STOP_WORDS:
                for field in METADATA_MATCH_FIELDS:
                    val = metadata.get(field)
                    if not val:
                        continue
                    if isinstance(val, dict):
                        tech = str(val.get("technology") or "").strip()
                        years = val.get("years")
                        if tech and tech.lower() not in STOP_WORDS and (
                            _match_token(tech, q_clean) or _match_token(q_clean, tech)
                        ):
                            display_val = f"{years}+ years in {tech}" if years is not None else tech
                            matched_field = {"field": field, "value": display_val}
                            text_score = max(text_score, 0.85)
                            break
                        if years is not None and re.search(
                            r"(?<![a-zA-Z0-9])" + re.escape(str(years)) + r"\+?\s*years?(?![a-zA-Z0-9])",
                            q_clean,
                            re.IGNORECASE,
                        ):
                            display_val = f"{years}+ years in {tech}" if tech else f"{years}+ years"
                            matched_field = {"field": field, "value": display_val}
                            text_score = max(text_score, 0.8)
                            break
                        continue

                    val_list = val if isinstance(val, list) else [val]
                    for v in val_list:
                        v_str = str(v).strip()
                        if not v_str or v_str.lower() in STOP_WORDS or len(v_str) < 2:
                            continue
                        if _match_token(q_clean, v_str) or _match_token(v_str, q_clean):
                            matched_field = {"field": field, "value": v}
                            text_score = max(text_score, 0.8)
                            break
                    if matched_field:
                        break

        # 3. Match keyword tokens in chunk text from query_text
        if query_text:
            tokens = [t.lower() for t in re.findall(r'[a-zA-Z0-9\+#\./]+', query_text) if t.lower() not in STOP_WORDS and len(t) > 2]
            if tokens:
                matches_count = sum(1 for t in tokens if _match_token(t, chunk_text) or _match_token(t, file_name))
                kw_ratio = matches_count / len(tokens)
                text_score = max(text_score, kw_ratio * 0.7)

        return float(text_score), matched_field

    def vector_search(self, query_vector, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Perform vector search using cosine similarity across all document chunk embeddings.
        """
        if not self.documents:
            return []

        query_vector = np.array(query_vector)
        vectors = np.array([doc["vector"] for doc in self.documents])

        query_norm = np.linalg.norm(query_vector)
        vector_norms = np.linalg.norm(vectors, axis=1)
        similarities = (vectors @ query_vector) / (vector_norms * query_norm)

        results = []
        for i, doc in enumerate(self.documents):
            results.append({
                **doc,
                "vector_score": float(similarities[i]),
                "score": float(similarities[i])
            })

        results.sort(key=lambda x: -x["vector_score"])
        if top_k is not None:
            results = results[:top_k]
        return results

    def text_search(
        self,
        query_text: Optional[str] = None,
        query_metadata: Optional[Dict[str, Any]] = None,
        top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Perform text search matching query text and extracted metadata against documents.
        """
        if not self.documents:
            return []

        results = []
        for doc in self.documents:
            t_score, matched_field = self._evaluate_text_match(
                doc,
                query_metadata=query_metadata,
                query_text=query_text
            )
            results.append({
                **doc,
                "text_score": t_score,
                "score": t_score,
                "matched_field": matched_field
            })

        results.sort(key=lambda x: -x["text_score"])
        if top_k is not None:
            results = results[:top_k]
        return results

    def search(
        self,
        query_vector,
        top_k: int = 3,
        query_text: Optional[str] = None,
        query_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Perform hybrid search combining vector search (embeddings) and text search (metadata + keywords).
        If experience is defined in query, higher experience candidates are prioritized and ranked higher.
        Deduplicates by resume file_name to return top candidates.
        """
        if not self.documents:
            return []

        # 1. Perform Vector Search (Cosine Similarity)
        query_vector = np.array(query_vector)
        vectors = np.array([doc["vector"] for doc in self.documents])

        query_norm = np.linalg.norm(query_vector)
        vector_norms = np.linalg.norm(vectors, axis=1)
        similarities = (vectors @ query_vector) / (vector_norms * query_norm)

        # 2. Perform Text Search & Scoring
        scores = np.zeros(len(self.documents))
        text_scores = np.zeros(len(self.documents))
        matches = [None] * len(self.documents)

        req_exp = (query_metadata or {}).get("experience") or {}
        req_years = req_exp.get("years")
        req_tech = req_exp.get("technology")
        prefer_higher = req_exp.get("prefer_higher", False)

        target_techs = []
        if req_tech:
            target_techs.append(req_tech)
        for s in ((query_metadata or {}).get("skills") or []):
            if s not in target_techs and s.lower() not in STOP_WORDS:
                target_techs.append(s)

        for i, doc in enumerate(self.documents):
            t_score, match = self._evaluate_text_match(
                doc,
                query_metadata=query_metadata,
                query_text=query_text
            )
            text_scores[i] = t_score
            matches[i] = match
            v_score = float(similarities[i])

            metadata = doc.get("metadata") or {}
            cand_exp = metadata.get("experience") or {}
            cand_years = cand_exp.get("years")
            cand_tech = cand_exp.get("technology")

            # Check if this candidate matches the target technology (if any specified)
            tech_matched = False
            if target_techs:
                for t_tech in target_techs:
                    if cand_tech and _match_token(t_tech, cand_tech):
                        tech_matched = True
                        break
                    for skill in metadata.get("skills", []):
                        if _match_token(t_tech, str(skill)):
                            tech_matched = True
                            break
                    if tech_matched:
                        break
            else:
                tech_matched = True

            if req_years is not None:
                # Query explicitly defined an experience requirement!
                if target_techs and not tech_matched:
                    # User requested specific tech, but candidate doesn't match it
                    scores[i] = min(0.35, (0.4 * v_score) + (0.2 * t_score))
                elif cand_years is not None:
                    exp_score, is_near_or_higher = calculate_experience_score(cand_years, req_years)
                    if is_near_or_higher:
                        # Candidate is in target experience zone (exact or mostly higher, near to requested)
                        # We combine exp_score with v_score and t_score so that within each experience tier,
                        # candidates with higher semantic relevance rank higher while preserving tier ordering.
                        scores[i] = exp_score + (0.15 * v_score) + (0.10 * min(t_score, 1.0))
                    else:
                        # Outside the target zone (too low or too far overqualified)
                        scores[i] = min(0.55, (0.4 * v_score) + (0.3 * exp_score))
                else:
                    # cand_years is unknown
                    scores[i] = min(0.45, (0.4 * v_score) + (0.2 * t_score))

            elif prefer_higher and cand_years is not None:
                # Query requested higher / senior experience
                if target_techs and not tech_matched:
                    scores[i] = min(0.35, (0.4 * v_score) + (0.2 * t_score))
                else:
                    exp_rank_bonus = 0.08 * cand_years
                    if match:
                        scores[i] = max(v_score, 1.0) + (0.1 * t_score) + exp_rank_bonus
                    else:
                        scores[i] = (0.6 * v_score) + (0.4 * t_score) + exp_rank_bonus
            else:
                if match:
                    scores[i] = max(v_score, 1.0) + (0.1 * t_score)
                else:
                    scores[i] = (0.6 * v_score) + (0.4 * t_score)

        # 3. Rank and Deduplicate by file_name
        ranked_indices = np.argsort(-scores)

        results = []
        seen_files = set()
        for index in ranked_indices:
            doc = self.documents[index]
            file_name = doc["metadata"]["file_name"]
            if file_name in seen_files:
                continue
            seen_files.add(file_name)

            results.append({
                **doc,
                "score": float(scores[index]),
                "vector_score": float(similarities[index]),
                "text_score": float(text_scores[index]),
                "matched_field": matches[index],
                "query_metadata": query_metadata
            })

            if len(results) == top_k:
                break

        return results
