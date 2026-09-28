from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

CURRENT_DIR = Path(__file__).resolve().parent
ROOT_DIR = CURRENT_DIR.parent.parent


class Settings(BaseSettings):
    app_name: str = "rag_resume_app"
    environment: str = "development"
    openai_api_key: str = ""
    model_name: str = "gpt-4o-mini"
    resumes: str = ""
    resumes_link: str = ""


    model_config = SettingsConfigDict(
        env_file=(
            str(ROOT_DIR / ".env"),
            str(ROOT_DIR / "rag_resume_app" / ".env"),
            ".env",
        ),
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
