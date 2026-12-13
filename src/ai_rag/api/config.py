import ipaddress
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from ai_rag.filereader import PROJECT_ROOT
from ai_rag.workspace_service import (
    DATABASE_PATH,
    FILE_STORAGE_ROOT,
    LOCAL_OWNER_ID,
)

load_dotenv(PROJECT_ROOT / ".env", override=False)


@dataclass(frozen=True)
class ApiSettings:
    host: str = "127.0.0.1"
    port: int = 8000
    api_prefix: str = "/api/v1"
    database_path: Path = DATABASE_PATH
    owner_id: str = LOCAL_OWNER_ID
    storage_root: Path = FILE_STORAGE_ROOT

    @classmethod
    def from_environment(cls) -> "ApiSettings":
        host = os.getenv("STUDY_API_HOST", "127.0.0.1").strip()
        if host.casefold() != "localhost":
            try:
                address = ipaddress.ip_address(host)
            except ValueError as error:
                raise ValueError(
                    "STUDY_API_HOST must be a loopback address."
                ) from error
            if not address.is_loopback:
                raise ValueError("STUDY_API_HOST must be a loopback address.")

        raw_port = os.getenv("STUDY_API_PORT", "8000")
        try:
            port = int(raw_port)
        except ValueError as error:
            raise ValueError("STUDY_API_PORT must be an integer.") from error
        if not 1 <= port <= 65535:
            raise ValueError("STUDY_API_PORT must be between 1 and 65535.")

        return cls(host=host, port=port)


def get_settings() -> ApiSettings:
    return ApiSettings.from_environment()
