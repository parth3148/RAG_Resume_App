import os
import re
import shutil
import urllib.parse
import zipfile
from pathlib import Path
from typing import Optional, Tuple
import requests
import gdown
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DOWNLOAD_DIR = PROJECT_ROOT / "rag_resume_app" / "data" / "resumes" / "downloaded_resumes"

ENV_KEYS = [
    "resumes",
    "RESUMES",
    "resume",
    "RESUME",
    "RESUMES_LINK",
    "RESUME_LINK",
    "RESUMES_URL",
    "RESUME_URL",
    "GOOGLE_DRIVE_FOLDER_URL",
    "RESUME_FOLDER_LINK",
    "RESUME_FOLDER_URL",
    "RESUMES_DRIVE_LINK",
    "DRIVE_LINK",
    "DATA_LINK",
    "DATA_URL",
]


def load_env_variables() -> None:
    """Loads environment variables from rag_resume_app/.env and root .env."""
    root_env = PROJECT_ROOT / ".env"
    app_env = PROJECT_ROOT / "rag_resume_app" / ".env"

    if app_env.exists():
        load_dotenv(app_env, override=False)
    if root_env.exists():
        load_dotenv(root_env, override=False)


def get_resumes_link() -> Optional[str]:
    """Retrieves the resume link from environment variables or .env file."""
    load_env_variables()
    for key in ENV_KEYS:
        val = os.getenv(key)
        if val and val.strip():
            cleaned = val.strip().strip("\"'").strip()
            if cleaned:
                return cleaned
    return None


def extract_gdrive_info(link: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Extracts Google Drive resource type ('folder', 'file', or 'id') and ID from a link.
    Returns (type, id) or (None, None) if not a Google Drive link.
    """
    if not link:
        return None, None

    # Check for Google Drive folder URL
    folder_match = re.search(
        r"drive\.google\.com/(?:drive/(?:u/\d+/)?folders/|open\?id=)([a-zA-Z0-9_-]+)",
        link,
    )
    if folder_match:
        return "folder", folder_match.group(1)

    # Check for /folders/<id> pattern
    folder_path_match = re.search(r"/folders/([a-zA-Z0-9_-]+)", link)
    if folder_path_match:
        return "folder", folder_path_match.group(1)

    # Check for Google Drive file URL
    file_match = re.search(
        r"drive\.google\.com/(?:file/d/|uc\?id=)([a-zA-Z0-9_-]+)",
        link,
    )
    if file_match:
        return "file", file_match.group(1)

    # Raw Google Drive ID (typically 28-33 alphanumeric/dash/underscore chars)
    if re.match(r"^[a-zA-Z0-9_-]{25,}$", link.strip()):
        return "id", link.strip()

    return None, None


def is_sharepoint_url(url: str) -> bool:
    """Returns True if the URL points to a SharePoint or OneDrive share link."""
    if not url:
        return False
    lower = url.lower()
    return "sharepoint.com" in lower or "1drv.ms" in lower or "onedrive.live.com" in lower


def download_sharepoint_folder(share_url: str, target_dir: Path) -> Path:
    """
    Downloads all folders and files from a SharePoint shared folder link recursively.
    Preserves exact folder and subfolder structure so resumes are categorized properly.
    """
    print(f"Connecting to SharePoint shared folder: {share_url}")
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "application/json;odata=verbose, text/html, */*",
    })

    # Step 1: Follow sharing link to acquire session cookies and the final redirected URL
    resp = session.get(share_url, allow_redirects=True, timeout=30)
    resp.raise_for_status()

    parsed_url = urllib.parse.urlparse(resp.url)
    base_origin = f"{parsed_url.scheme}://{parsed_url.netloc}"
    query_params = urllib.parse.parse_qs(parsed_url.query)

    root_folder_rel = query_params.get("id", [""])[0]
    if not root_folder_rel:
        root_folder_rel = parsed_url.path

    # Extract site path prefix, e.g. /sites/pm_sop
    path_parts = root_folder_rel.split("/")
    if len(path_parts) >= 3 and path_parts[1] == "sites":
        site_prefix = f"/sites/{path_parts[2]}"
    else:
        site_prefix = ""

    site_url = f"{base_origin}{site_prefix}"
    root_folder_name = root_folder_rel.rstrip("/").split("/")[-1] or "SharePoint_Resumes"
    destination_root = target_dir / root_folder_name
    destination_root.mkdir(parents=True, exist_ok=True)

    print(f"SharePoint Site: {site_url}")
    print(f"Root Folder: {root_folder_name}")
    print(f"Saving to local path: {destination_root}")

    downloaded_files = 0
    skipped_files = 0

    def sync_sp_folder(folder_rel_path: str, local_folder: Path):
        nonlocal downloaded_files, skipped_files
        local_folder.mkdir(parents=True, exist_ok=True)
        enc_path = folder_rel_path.replace("'", "''")
        api_base = f"{site_url}/_api/web/GetFolderByServerRelativeUrl('{enc_path}')"

        # Download all files in this folder
        try:
            files_resp = session.get(
                f"{api_base}/Files",
                headers={"Accept": "application/json;odata=verbose"},
                timeout=30,
            )
            if files_resp.status_code == 200:
                files_data = files_resp.json().get("d", {}).get("results", [])
                for file_info in files_data:
                    file_name = file_info.get("Name")
                    file_size = int(file_info.get("Length", 0))
                    file_rel = file_info.get("ServerRelativeUrl")
                    if not file_name or file_name.startswith("~"):
                        continue

                    local_file_path = local_folder / file_name

                    # Skip if already downloaded and size matches
                    if local_file_path.exists() and local_file_path.stat().st_size == file_size:
                        skipped_files += 1
                        continue

                    download_url = f"{base_origin}{file_rel}"
                    try:
                        file_resp = session.get(download_url, stream=True, timeout=60)
                        if file_resp.status_code == 200:
                            with open(local_file_path, "wb") as f:
                                for chunk in file_resp.iter_content(chunk_size=16384):
                                    if chunk:
                                        f.write(chunk)
                            downloaded_files += 1
                            print(f"  Downloaded: [{local_folder.name}] {file_name} ({file_size} bytes)")
                        else:
                            print(f"  Warning: Failed to download '{file_name}' (status: {file_resp.status_code})")
                    except Exception as err:
                        print(f"  Warning: Error downloading '{file_name}': {err}")
        except Exception as err:
            print(f"  Warning: Could not fetch files for '{folder_rel_path}': {err}")

        # Recursively download subfolders
        try:
            sub_resp = session.get(
                f"{api_base}/Folders",
                headers={"Accept": "application/json;odata=verbose"},
                timeout=30,
            )
            if sub_resp.status_code == 200:
                subfolders = sub_resp.json().get("d", {}).get("results", [])
                for sf in subfolders:
                    sub_name = sf.get("Name")
                    sub_rel = sf.get("ServerRelativeUrl")
                    if sub_name and not sub_name.startswith("_") and sub_name != "Forms":
                        sync_sp_folder(sub_rel, local_folder / sub_name)
        except Exception as err:
            print(f"  Warning: Could not fetch subfolders for '{folder_rel_path}': {err}")

    sync_sp_folder(root_folder_rel, destination_root)
    print(f"\nSharePoint download complete: {downloaded_files} downloaded, {skipped_files} skipped (already up to date).")
    return destination_root


def _extract_zip_archive(zip_path: Path, target_dir: Path) -> None:
    """Extracts a zip file into target_dir safely, handling subfolders."""
    print(f"Extracting zip archive '{zip_path.name}' into '{target_dir}'...")
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(target_dir)


def download_from_direct_url(url: str, target_dir: Path) -> Path:
    """Downloads a file from a direct HTTP/HTTPS URL, extracting it if it's a zip."""
    target_dir.mkdir(parents=True, exist_ok=True)

    # Handle Dropbox direct download link conversion
    if "dropbox.com" in url and "dl=0" in url:
        url = url.replace("dl=0", "dl=1")

    print(f"Downloading from direct URL: {url}...")
    temp_file = target_dir / "_temp_download.zip"
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()

    with open(temp_file, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)

    if zipfile.is_zipfile(temp_file):
        _extract_zip_archive(temp_file, target_dir)
        temp_file.unlink(missing_ok=True)
    else:
        content_disposition = response.headers.get("content-disposition", "")
        filename_match = re.search(r'filename=["\']?([^"\']+)["\']?', content_disposition)
        if filename_match:
            final_name = filename_match.group(1)
        else:
            final_name = url.split("?")[0].rstrip("/").split("/")[-1] or "downloaded_file"

        final_path = target_dir / final_name
        shutil.move(str(temp_file), str(final_path))
        print(f"Downloaded file saved as '{final_path.name}'.")

    return target_dir


def download_resumes_from_link(
    link: Optional[str] = None,
    destination_dir: Optional[str | Path] = None,
) -> str:
    """
    Downloads resumes from a provided link (SharePoint folder, Google Drive folder, Drive file/zip, or direct URL)
    or from the `resumes` / `RESUMES_LINK` environment variable in .env.

    Preserves folder and subfolder structure so that each folder with resumes is ingested.
    """
    if not link:
        link = get_resumes_link()

    if not link:
        raise ValueError(
            "No resume link provided.\n"
            "Please add `resumes=<your_link>` in `rag_resume_app/.env` "
            "or pass the link parameter to `ingest_resumes_from_link(link)`."
        )

    link = link.strip().strip("\"'").strip()

    # If it's a local folder path, use it directly
    local_path = Path(link)
    if local_path.exists() and local_path.is_dir():
        print(f"Using local resumes directory: {local_path.resolve()}")
        return str(local_path.resolve())

    # Set up destination directory
    target_path = Path(destination_dir) if destination_dir else DEFAULT_DOWNLOAD_DIR
    target_path.mkdir(parents=True, exist_ok=True)

    # Check for SharePoint URL
    if is_sharepoint_url(link):
        target_path = download_sharepoint_folder(link, target_path)

    else:
        gdrive_type, gdrive_id = extract_gdrive_info(link)

        if gdrive_type == "folder":
            print(f"Detected Google Drive folder (ID: {gdrive_id}).")
            print(f"Downloading folder contents to: {target_path}...")
            try:
                gdown.download_folder(
                    id=gdrive_id,
                    output=str(target_path),
                    quiet=False,
                    use_cookies=False,
                    resume=True,
                )
            except Exception as e:
                raise RuntimeError(
                    f"Failed to download Google Drive folder: {e}\n"
                    "Please make sure the Google Drive folder sharing setting is set to: 'Anyone with the link can view'."
                ) from e

        elif gdrive_type == "file":
            print(f"Detected Google Drive file (ID: {gdrive_id}).")
            temp_file = target_path / "_gdrive_download.zip"
            try:
                gdown.download(
                    id=gdrive_id,
                    output=str(temp_file),
                    quiet=False,
                    fuzzy=True,
                )
            except Exception as e:
                raise RuntimeError(
                    f"Failed to download Google Drive file: {e}\n"
                    "Please make sure the Google Drive file sharing setting is set to: 'Anyone with the link can view'."
                ) from e

            if temp_file.exists() and zipfile.is_zipfile(temp_file):
                _extract_zip_archive(temp_file, target_path)
                temp_file.unlink(missing_ok=True)

        elif gdrive_type == "id":
            print(f"Attempting to download Google Drive resource (ID: {gdrive_id})...")
            try:
                gdown.download_folder(
                    id=gdrive_id,
                    output=str(target_path),
                    quiet=False,
                    use_cookies=False,
                    resume=True,
                )
            except Exception:
                temp_file = target_path / "_gdrive_download.zip"
                gdown.download(id=gdrive_id, output=str(temp_file), quiet=False, fuzzy=True)
                if temp_file.exists() and zipfile.is_zipfile(temp_file):
                    _extract_zip_archive(temp_file, target_path)
                    temp_file.unlink(missing_ok=True)

        elif link.startswith("http://") or link.startswith("https://"):
            download_from_direct_url(link, target_path)

        else:
            raise ValueError(
                f"Unsupported link format: '{link}'. "
                "Please provide a valid SharePoint link, Google Drive folder link, file link, direct download URL, or local folder path."
            )

    # Post-download inspection: count resumes across all nested folders
    supported_extensions = {".pdf", ".docx", ".txt"}
    all_files = [f for f in target_path.rglob("*") if f.is_file() and f.suffix.lower() in supported_extensions]
    subfolders = {f.parent for f in all_files}

    print(f"\nDownload summary for '{target_path}':")
    print(f" - Total resume files found: {len(all_files)}")
    print(f" - Folders/subfolders containing resumes: {len(subfolders)}")
    for sf in sorted(subfolders):
        count = sum(1 for f in all_files if f.parent == sf)
        try:
            rel_path = sf.relative_to(target_path)
        except ValueError:
            rel_path = sf.name
        print(f"   * [{rel_path}]: {count} file(s)")

    if not all_files:
        print(f"Warning: No .pdf, .docx, or .txt resumes found under '{target_path}'.")

    return str(target_path.resolve())
