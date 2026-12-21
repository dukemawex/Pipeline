from __future__ import annotations

import ipaddress
from pathlib import PurePosixPath
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, field_validator, model_validator


class PipelineInput(BaseModel):
    idea: str = Field(min_length=10, max_length=4000)
    research_notes: str = Field(default="", max_length=30000)
    source_urls: list[str] = Field(default_factory=list, max_length=5)
    constraints: str = Field(default="", max_length=10000)
    target_repository: str = Field(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
    base_branch: str = Field(
        default="main",
        max_length=128,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$",
    )
    space_owner: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9-]{0,38}$")
    space_name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,96}$")
    space_sdk: Literal["static", "gradio", "streamlit", "docker"] = "static"
    model: Literal[
        "mistral-large-latest", "mistral-medium-latest", "mistral-small-latest"
    ] = "mistral-large-latest"
    dry_run: bool = True

    @field_validator("idea")
    @classmethod
    def validate_idea(cls, value: str) -> str:
        stripped = value.strip()
        if len(stripped) < 10:
            raise ValueError("idea must contain at least 10 non-whitespace characters")
        return stripped

    @field_validator("research_notes", "constraints")
    @classmethod
    def strip_optional_text(cls, value: str) -> str:
        return value.strip()

    @field_validator("source_urls")
    @classmethod
    def validate_source_urls(cls, values: list[str]) -> list[str]:
        for value in values:
            parsed = urlsplit(value)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                raise ValueError("source URLs must be absolute HTTP(S) URLs")
            if parsed.username or parsed.password:
                raise ValueError("source URLs must not contain credentials")
            host = parsed.hostname.rstrip(".").lower()
            if host == "localhost" or host.endswith(".local"):
                raise ValueError("local source URLs are not allowed")
            try:
                address = ipaddress.ip_address(host)
            except ValueError:
                continue
            if not address.is_global:
                raise ValueError("private source IP addresses are not allowed")
        return values

    @field_validator("base_branch")
    @classmethod
    def validate_base_branch(cls, value: str) -> str:
        if (
            not value
            or value.startswith(("/", "-"))
            or value.endswith(("/", ".", ".lock"))
            or ".." in value
            or "@{" in value
            or "\\" in value
            or any(ord(character) < 32 for character in value)
        ):
            raise ValueError("invalid base branch")
        return value

    @property
    def owner(self) -> str:
        return self.target_repository.split("/", 1)[0]

    @property
    def repo(self) -> str:
        return self.target_repository.split("/", 1)[1]


class GeneratedFile(BaseModel):
    path: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=50000)

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        if "\\" in value or any(character.isspace() for character in value):
            raise ValueError("file paths must not contain backslashes or whitespace")
        path = PurePosixPath(value)
        if path.is_absolute() or value.endswith("/"):
            raise ValueError("file paths must be relative file paths")
        parts = value.split("/")
        if any(part in {"", ".", ".."} for part in parts):
            raise ValueError(
                "file paths must not contain empty, current, or parent segments"
            )
        lowered = [part.lower() for part in parts]
        if any(part in {".git", ".pipeline"} for part in lowered):
            raise ValueError("generated files must not overwrite metadata directories")
        denied = {
            ".env",
            ".npmrc",
            ".netrc",
            "id_rsa",
            "id_ed25519",
            "credentials",
            "credentials.json",
        }
        if any(part in denied for part in lowered) or any(
            part.endswith((".pem", ".key", ".p12")) for part in lowered
        ):
            raise ValueError(
                "generated files must not contain credentials or private keys"
            )
        return value


class PrototypeArtifact(BaseModel):
    summary: str = Field(min_length=1, max_length=4000)
    files: list[GeneratedFile] = Field(min_length=1, max_length=30)

    @model_validator(mode="after")
    def validate_files(self) -> PrototypeArtifact:
        paths = [file.path for file in self.files]
        if len(paths) != len(set(paths)):
            raise ValueError("generated file paths must be unique")
        if sum(len(file.content) for file in self.files) > 150000:
            raise ValueError("generated prototype exceeds the 150000 character budget")
        return self

    def validate_for_sdk(self, sdk: str) -> None:
        paths = {file.path for file in self.files}
        required = {"README.md", "decisions.md", "v2-features.md"}
        required.add(
            {
                "static": "index.html",
                "gradio": "app.py",
                "streamlit": "app.py",
                "docker": "Dockerfile",
            }[sdk]
        )
        missing = sorted(required - paths)
        if missing:
            raise ValueError(
                f"prototype is missing required files: {', '.join(missing)}"
            )
        if not any(
            any(part in {"tests", "__tests__"} for part in PurePosixPath(path).parts)
            for path in paths
        ):
            raise ValueError("prototype must include tests under tests or __tests__")


class GitHubPublishResult(BaseModel):
    branch: str
    url: str
    reused: bool


class SpaceDeployResult(BaseModel):
    url: str
    visibility: str
    reused: bool
