from pathlib import Path
from pypdf import PdfReader
from docx import Document


class DocumentLoader:
    def __init__(self, directory):
        self.directory = Path(rf'{directory}')


    def load_documents_with_text(self):

        if not self.directory.exists():
            return []

        documents = []

        for file in self.directory.rglob("*"):
            if not file.is_file():
                continue

            text = ""
            try:
                # PDF
                if file.suffix.lower() == ".pdf":
                    reader = PdfReader(file)
                    for page in reader.pages:
                        page_text = page.extract_text()
                        if page_text:
                            text += page_text + "\n"

                # DOCX
                elif file.suffix.lower() == ".docx":
                    doc = Document(file)
                    for paragraph in doc.paragraphs:
                        text += paragraph.text + "\n"

                # TXT
                elif file.suffix.lower() == ".txt":
                    with open(file, "r", encoding="utf-8", errors="ignore") as f:
                        text = f.read()

                # Ignore other file types
                else:
                    continue

            except Exception as e:
                print(f"Warning: Could not parse '{file.name}': {e}")
                continue

            if not text.strip():
                print(f"Warning: No text could be extracted from '{file.name}', skipping.")
                continue

            documents.append({
                "file_path": str(file),
                "text": text
            })

        return documents