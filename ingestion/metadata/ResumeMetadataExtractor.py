import os
import re
from pathlib import Path
import gliner
from gliner import GLiNER


# Known technologies (ordered by specificity)
KNOWN_TECHNOLOGIES = [
    'Sitecore SXA', 'Sitecore', '.NET Core', '.NET', 'Contentful', 'Contentstack',
    'Optimizely', 'Kentico', 'Strapi', 'Sanity', 'Umbraco', 'React', 'SFDC',
    'UI.UX Designer', 'UI.UX', 'UI/UX', 'Quality Analyst Automation', 'Quality Analyst', 'QA Automation', 'QA',
    'Python', 'Java', 'Angular', 'Vue', 'Node.js', 'Node', 'GraphQL', 'AWS', 'Azure', 'Docker', 'Kubernetes'
]

GENERIC_QUERY_WORDS = {
    'candidate', 'candidates', 'resume', 'resumes', 'job', 'jobs', 'profile', 'profiles',
    'developer', 'developers', 'engineer', 'engineers', 'person', 'people', 'someone', 'anyone',
    'experience', 'years', 'year', 'yrs', 'yr', 'skill', 'skills', 'work', 'worked', 'working',
    'team', 'member', 'members', 'role', 'roles'
}


class ResumeMetadataExtractor:

    def __init__(self):

        self.model = GLiNER.from_pretrained(
            "urchade/gliner_base"
        )

        self.labels = [
            "person name",
            "email address",
            "mobile phone number",
            "location",
            "skill",
            "certification"
        ]

    @staticmethod
    def extract_experience_from_filename(file_name: str) -> dict:
        """
        Extract years of experience and specific technology from resume filename.
        Example: '05+ Software Developer - Sitecore Jaydeep K _2026_07.docx'
        -> {'years': 5, 'technology': 'Sitecore'}
        """
        if not file_name:
            return {"years": None, "technology": None}

        basename = os.path.basename(file_name)
        stem = Path(basename).stem

        # Extract years: e.g. '05+', '5+', '12+', '3 years', etc.
        year_match = re.search(r'(?:^|[\s_\-])(\d+(?:\.\d+)?)\s*(?:\+|years?|yrs?)', stem, re.IGNORECASE)
        years = None
        if year_match:
            val = year_match.group(1)
            years = float(val) if '.' in val else int(val)

        # Clean dates like 2026_07, 2026-09, etc.
        cleaned = re.sub(r'[\s_]+20\d\d[_\-]\d\d.*$', '', stem)

        matched_tech = None

        # Check segments split by hyphen
        parts = [p.strip() for p in cleaned.split('-') if p.strip()]
        if len(parts) >= 2:
            # Check segment after the hyphen (e.g. 'Strapi Shivanand', '.NET Core Parth')
            for tech in KNOWN_TECHNOLOGIES:
                pattern = re.escape(tech).replace(r'\ ', r'[\s_]+')
                if re.search(pattern, parts[1], re.IGNORECASE):
                    matched_tech = tech
                    break

            if not matched_tech and len(parts) >= 3:
                for tech in KNOWN_TECHNOLOGIES:
                    pattern = re.escape(tech).replace(r'\ ', r'[\s_]+')
                    if re.search(pattern, parts[2], re.IGNORECASE):
                        matched_tech = tech
                        break

        # If still not found, check the full cleaned filename
        if not matched_tech:
            for tech in KNOWN_TECHNOLOGIES:
                pattern = re.escape(tech).replace(r'\ ', r'[\s_]+')
                if re.search(pattern, cleaned, re.IGNORECASE):
                    matched_tech = tech
                    break

        # Fallback: if not in known technologies, take the first word after hyphen if present
        if not matched_tech and len(parts) >= 2:
            words = parts[1].split()
            if words:
                matched_tech = words[0]

        # If not yet found, check parent folder names (useful when resumes are grouped into folders)
        if file_name:
            try:
                parent_parts = list(Path(file_name).parts[:-1])
                for parent_folder in reversed(parent_parts[-3:]):
                    if years is None:
                        parent_year_match = re.search(
                            r'(?:^|[\s_\-])(\d+(?:\.\d+)?)\s*(?:\+|years?|yrs?)',
                            parent_folder,
                            re.IGNORECASE,
                        )
                        if parent_year_match:
                            pval = parent_year_match.group(1)
                            years = float(pval) if '.' in pval else int(pval)

                    if not matched_tech:
                        for tech in KNOWN_TECHNOLOGIES:
                            pattern = re.escape(tech).replace(r'\ ', r'[\s_]+')
                            if re.search(pattern, parent_folder, re.IGNORECASE):
                                matched_tech = tech
                                break
            except Exception:
                pass

        # Normalize naming
        if matched_tech:
            if matched_tech in ['UI.UX', 'UI.UX Designer']:
                matched_tech = 'UI/UX'
            elif matched_tech == 'Quality Analyst Automation':
                matched_tech = 'QA Automation'
            elif matched_tech == 'Quality Analyst':
                matched_tech = 'Quality Analyst'

        return {
            "years": years,
            "technology": matched_tech
        }

    def extract(self, sentences, file_name):

        metadata = {
            "file_name": file_name,
            "name": None,
            "email": None,
            "mobile": None,
            "location": None,
            "skills": [],
            "certifications": [],
            "experience": self.extract_experience_from_filename(file_name)
        }

        for sentence in sentences:

            entities = self.model.predict_entities(
                sentence,
                self.labels,
                threshold=0.5
            )

            for entity in entities:

                value = entity["text"].strip()
                label = entity["label"].lower()

                if label == "person name":

                    if metadata["name"] is None:
                        metadata["name"] = value

                elif label == "email address":

                    if metadata["email"] is None:
                        metadata["email"] = value

                elif label == "mobile phone number":

                    if metadata["mobile"] is None:
                        metadata["mobile"] = value

                elif label == "location":

                    if metadata["location"] is None:
                        metadata["location"] = value

                elif label == "skill":

                    if value not in metadata["skills"]:
                        metadata["skills"].append(value)

                elif label == "certification":

                    if value not in metadata["certifications"]:
                        metadata["certifications"].append(value)

        exp_tech = metadata["experience"].get("technology")
        if exp_tech and exp_tech not in metadata["skills"]:
            metadata["skills"].append(exp_tech)

        return metadata

    def extract_from_query(self, query: str) -> dict:
        """
        Extract structured metadata from user query:
        - Experience (years, technology, and prefer_higher flag)
        - Candidate name
        - Skills / technologies
        - Location
        - Certifications
        - Contact info (email/mobile if any)
        """
        if not query:
            return {
                "name": None,
                "email": None,
                "mobile": None,
                "location": None,
                "skills": [],
                "certifications": [],
                "experience": {"years": None, "technology": None, "prefer_higher": False},
                "raw_query": query
            }

        # 1. Extract years of experience using enhanced regex
        year_match = re.search(
            r'(?:(?:at\s+least|min(?:imum)?|more\s+than|higher\s+than|greater\s+than|around|about|approx(?:imately)?)\s+)?'
            r'(\d+(?:\.\d+)?)\s*(?:\+|years?|yrs?)(?:\s*(?:of\s*)?experience)?'
            r'|'
            r'(?:experience(?:\s+of)?(?:\s*:)?\s*)(\d+(?:\.\d+)?)\s*(?:\+)?\s*(?:years?|yrs?)?'
            r'|'
            r'(?:^|[\s_\-])(\d+(?:\.\d+)?)\s*\+\s*(?:years?|yrs?|developer|engineer)?',
            query,
            re.IGNORECASE
        )
        years = None
        if year_match:
            val = next((g for g in year_match.groups() if g is not None), None)
            if val:
                years = float(val) if '.' in val else int(val)

        # Detect intent for higher / highest experience
        prefer_higher = bool(re.search(
            r'\b(highest|most|maximum|higher|more|top|senior)\s+(?:experience|experienced)\b|\b(?:experience|experienced)\s+(?:is\s+)?(?:higher|highest|more|maximum)\b',
            query,
            re.IGNORECASE
        )) or (years is not None)

        # 2. Extract entities using GLiNER model
        metadata = {
            "name": None,
            "email": None,
            "mobile": None,
            "location": None,
            "skills": [],
            "certifications": [],
            "experience": {"years": years, "technology": None, "prefer_higher": prefer_higher},
            "raw_query": query
        }

        try:
            entities = self.model.predict_entities(
                query,
                self.labels,
                threshold=0.4
            )
            for entity in entities:
                value = entity["text"].strip()
                val_lower = value.lower()
                label = entity["label"].lower()

                # Filter out generic words
                if val_lower in GENERIC_QUERY_WORDS or len(value) < 2:
                    continue

                if label == "person name":
                    if metadata["name"] is None:
                        metadata["name"] = value
                elif label == "email address":
                    if metadata["email"] is None:
                        metadata["email"] = value
                elif label == "mobile phone number":
                    if metadata["mobile"] is None:
                        metadata["mobile"] = value
                elif label == "location":
                    if metadata["location"] is None:
                        metadata["location"] = value
                elif label == "skill":
                    if value not in metadata["skills"]:
                        metadata["skills"].append(value)
                elif label == "certification":
                    if value not in metadata["certifications"]:
                        metadata["certifications"].append(value)
        except Exception:
            pass

        # 3. Known technologies check via regex
        matched_techs = []
        for tech in KNOWN_TECHNOLOGIES:
            pattern = r"(?<![a-zA-Z0-9])" + re.escape(tech).replace(r'\ ', r'[\s_]+') + r"(?![a-zA-Z0-9])"
            if re.search(pattern, query, re.IGNORECASE):
                norm_tech = tech
                if norm_tech in ['UI.UX', 'UI.UX Designer']:
                    norm_tech = 'UI/UX'
                elif norm_tech == 'Quality Analyst Automation':
                    norm_tech = 'QA Automation'
                elif norm_tech == 'Quality Analyst':
                    norm_tech = 'Quality Analyst'

                if norm_tech not in metadata["skills"]:
                    metadata["skills"].append(norm_tech)
                if norm_tech not in matched_techs:
                    matched_techs.append(norm_tech)

        # 4. Associate technology with experience
        if matched_techs:
            metadata["experience"]["technology"] = matched_techs[0]
        elif metadata["skills"]:
            metadata["experience"]["technology"] = metadata["skills"][0]

        return metadata