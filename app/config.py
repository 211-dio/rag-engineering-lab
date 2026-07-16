import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# 项目根目录
BASE_DIR = Path(__file__).resolve().parent.parent

# 加载项目根目录下的.env文件
load_dotenv(BASE_DIR / ".env")

@dataclass(frozen=True)
class Settings:
    app_env: str
    log_level: str
    llm_provider: str
    llm_model: str
    llm_api_key: str
    llm_base_url: str

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            app_env=os.getenv("APP_ENV", "development"),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            llm_provider=os.getenv("LLM_PROVIDER", "mock"),
            llm_model=os.getenv("LLM_MODEL", "mock-model"),
            llm_api_key=os.getenv("LLM_API_KEY", ""),
            llm_base_url=os.getenv("LLM_BASE_URL", ""),
        )

settings = Settings.from_env()