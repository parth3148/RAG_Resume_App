import os
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from rag_resume_app.ingestion.link_downloader import (
    extract_gdrive_info,
    download_resumes_from_link,
)
from rag_resume_app.ingestion.document_loader import DocumentLoader
from rag_resume_app.ingestion.metadata import ResumeMetadataExtractor


def test_extract_gdrive_info_folder_urls():
    urls = [
        ("https://drive.google.com/drive/folders/1ABC_xyz-123", ("folder", "1ABC_xyz-123")),
        ("https://drive.google.com/drive/u/0/folders/1ABC_xyz-123?usp=sharing", ("folder", "1ABC_xyz-123")),
        ("https://drive.google.com/drive/u/1/folders/1ABC_xyz-123", ("folder", "1ABC_xyz-123")),
        ("https://drive.google.com/open?id=1ABC_xyz-123", ("folder", "1ABC_xyz-123")),
    ]
    for url, expected in urls:
        result = extract_gdrive_info(url)
        assert result == expected, f"Failed for {url}: got {result}, expected {expected}"


def test_extract_gdrive_info_file_urls():
    urls = [
        ("https://drive.google.com/file/d/1FILE_id_456/view?usp=sharing", ("file", "1FILE_id_456")),
        ("https://drive.google.com/uc?id=1FILE_id_456", ("file", "1FILE_id_456")),
    ]
    for url, expected in urls:
        result = extract_gdrive_info(url)
        assert result == expected, f"Failed for {url}: got {result}, expected {expected}"


def test_document_loader_nested_folders():
    with tempfile.TemporaryDirectory() as temp_dir:
        base = Path(temp_dir)
        folder1 = base / "Sitecore_Developers"
        folder2 = base / "QA_Engineers" / "Senior"
        folder1.mkdir(parents=True)
        folder2.mkdir(parents=True)

        file1 = folder1 / "05+ Developer - Sitecore Alice.txt"
        file2 = folder2 / "07+ QA Automation - Bob.txt"
        file1.write_text("Experienced Sitecore developer with 5+ years building CMS solutions.", encoding="utf-8")
        file2.write_text("Senior QA Automation Engineer skilled in Cypress and Selenium.", encoding="utf-8")

        loader = DocumentLoader(temp_dir)
        docs = loader.load_documents_with_text()

        assert len(docs) == 2
        file_names = {Path(d["file_path"]).name for d in docs}
        assert "05+ Developer - Sitecore Alice.txt" in file_names
        assert "07+ QA Automation - Bob.txt" in file_names


def test_metadata_extraction_with_folder_context():
    extractor = ResumeMetadataExtractor()

    # Case 1: Filename has experience & technology
    meta1 = extractor.extract_experience_from_filename("C:/resumes/05+ Software Developer - Sitecore Jaydeep K.docx")
    assert meta1["years"] == 5
    assert meta1["technology"] == "Sitecore"

    # Case 2: Parent folder has technology and experience
    meta2 = extractor.extract_experience_from_filename("C:/resumes/Sitecore Developers/03+ Alex_Resume.docx")
    assert meta2["years"] == 3
    assert meta2["technology"] == "Sitecore"

    # Case 3: Category in parent folder, candidate name in file
    meta3 = extractor.extract_experience_from_filename("C:/resumes/04+ React Developers/John_Doe.docx")
    assert meta3["years"] == 4
    assert meta3["technology"] == "React"


def test_download_resumes_local_dir_and_zip():
    with tempfile.TemporaryDirectory() as temp_dir:
        base = Path(temp_dir)
        resumes_folder = base / "my_resumes" / "folderA"
        resumes_folder.mkdir(parents=True)
        (resumes_folder / "test_resume.txt").write_text("Hello resume content", encoding="utf-8")

        # Passing local path directly should work without errors
        res = download_resumes_from_link(str(base / "my_resumes"))
        assert Path(res).exists()

        # Test zip creation and extraction
        zip_path = base / "archive.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("subfolder/candidate.txt", "Candidate in zip subfolder")

        extract_dest = base / "extracted_out"
        extract_dest.mkdir()
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dest)

        loader = DocumentLoader(str(extract_dest))
        docs = loader.load_documents_with_text()
        assert len(docs) == 1
        assert "Candidate in zip subfolder" in docs[0]["text"]


def test_get_resumes_link_env_keys():
    from rag_resume_app.ingestion.link_downloader import get_resumes_link
    original = os.environ.get("resumes")
    try:
        os.environ["resumes"] = "https://drive.google.com/drive/folders/sample_folder_id"
        assert get_resumes_link() == "https://drive.google.com/drive/folders/sample_folder_id"
        del os.environ["resumes"]
        os.environ["RESUMES"] = "https://drive.google.com/drive/folders/sample_upper_id"
        assert get_resumes_link() == "https://drive.google.com/drive/folders/sample_upper_id"
    finally:
        os.environ.pop("resumes", None)
        os.environ.pop("RESUMES", None)
        if original:
            os.environ["resumes"] = original


if __name__ == "__main__":
    print("Running test_extract_gdrive_info_folder_urls...")
    test_extract_gdrive_info_folder_urls()
    print("Running test_extract_gdrive_info_file_urls...")
    test_extract_gdrive_info_file_urls()
    print("Running test_document_loader_nested_folders...")
    test_document_loader_nested_folders()
    print("Running test_metadata_extraction_with_folder_context...")
    test_metadata_extraction_with_folder_context()
    print("Running test_download_resumes_local_dir_and_zip...")
    test_download_resumes_local_dir_and_zip()
    print("Running test_get_resumes_link_env_keys...")
    test_get_resumes_link_env_keys()
    print("All tests passed successfully!")


