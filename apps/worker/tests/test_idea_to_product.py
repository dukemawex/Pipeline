from __future__ import annotations

import base64
import json
from collections.abc import Callable
from typing import Any

import pytest
from mistralai import workflows
from mistralai.workflows.plugins.mistralai.connectors import ConnectorClient
from pydantic import ValidationError
from worker.pipeline_models import GeneratedFile, PipelineInput, PrototypeArtifact
from worker.workflows import idea_to_product as module


class FakeConnector(ConnectorClient):
    def __init__(self, handler: Callable[[str, dict[str, Any]], Any]) -> None:
        self.handler = handler
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call_tool(
        self, tool_name: str, arguments: dict[str, Any] | None = None
    ) -> Any:
        payload = arguments or {}
        self.calls.append((tool_name, payload))
        return self.handler(tool_name, payload)


def make_input(**overrides: Any) -> PipelineInput:
    values: dict[str, Any] = {
        "idea": "Build a private meal planning assistant for busy families",
        "research_notes": "Users want a shared weekly plan.",
        "target_repository": "acme/meals",
        "space_owner": "acme",
        "space_name": "meals-mvp",
        "dry_run": False,
    }
    values.update(overrides)
    return PipelineInput(**values)


def make_prototype() -> PrototypeArtifact:
    return PrototypeArtifact(
        summary="A small static meal planner with tests.",
        files=[
            GeneratedFile(
                path="index.html", content="<html><body>Meal planner</body></html>"
            ),
            GeneratedFile(path="README.md", content="# Meals\nRun the tests."),
            GeneratedFile(path="decisions.md", content="# Decisions\nStatic MVP."),
            GeneratedFile(path="v2-features.md", content="# Later\nSharing."),
            GeneratedFile(
                path="tests/test_app.py", content="def test_app():\n    assert True\n"
            ),
        ],
    )


def test_input_rejects_private_source_addresses() -> None:
    with pytest.raises(ValidationError):
        make_input(source_urls=["http://127.0.0.1/admin"])


def test_input_rejects_blank_idea_after_trimming() -> None:
    with pytest.raises(ValidationError):
        make_input(idea="          ")


def test_input_rejects_invalid_branch_names() -> None:
    with pytest.raises(ValidationError):
        make_input(base_branch="main branch")


def test_generated_files_reject_credentials_and_parent_paths() -> None:
    with pytest.raises(ValidationError):
        GeneratedFile(path=".env", content="TOKEN=value")
    with pytest.raises(ValidationError):
        GeneratedFile(path="../outside.txt", content="outside")


def test_prototype_requires_sdk_entrypoint_and_tests() -> None:
    prototype = make_prototype()
    prototype.validate_for_sdk("static")
    with pytest.raises(ValueError, match="app.py"):
        prototype.validate_for_sdk("gradio")
    prototype.files = [
        file for file in prototype.files if not file.path.startswith("tests/")
    ]
    with pytest.raises(ValueError, match="tests"):
        prototype.validate_for_sdk("static")
    prototype.files.append(
        GeneratedFile(
            path="__tests__/test_app.py", content="def test_app():\n    assert True\n"
        )
    )
    prototype.validate_for_sdk("static")


async def test_research_stage_combines_connector_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    async def fake_complete(model: str, system: str, user: str) -> str:
        captured.update(model=model, system=system, user=user)
        return "research brief"

    monkeypatch.setattr(module, "_complete_text", fake_complete)
    tavily = FakeConnector(
        lambda name, arguments: {"results": [{"url": "https://example.com"}]}
    )
    firecrawl = FakeConnector(lambda name, arguments: {"markdown": "source text"})
    hugging_face = FakeConnector(lambda name, arguments: {"results": []})

    result = await module.research_stage.__original_func__(
        make_input(source_urls=["https://example.com/research"]),
        tavily_client=tavily,
        firecrawl_client=firecrawl,
        hf_client=hugging_face,
    )

    assert result == "research brief"
    payload = json.loads(captured["user"])
    web_search = json.loads(payload["web_search"])
    supplied_source = json.loads(payload["supplied_sources"][0])
    assert web_search["results"][0]["url"] == "https://example.com"
    assert supplied_source["markdown"] == "source text"
    assert firecrawl.calls[0][1]["objective"]
    assert len(hugging_face.calls[0][1]["operations"]) == 2


async def test_github_publish_creates_draft_pr_with_manifest() -> None:
    input = make_input()
    prototype = make_prototype()
    branch, _, files = module._github_plan(input, prototype, "PRD")
    calls: list[tuple[str, dict[str, Any]]] = []

    def handler(name: str, arguments: dict[str, Any]) -> Any:
        calls.append((name, arguments))
        if name == "list_branches":
            return []
        if name == "list_pull_requests":
            return []
        if name == "create_pull_request":
            return {"html_url": "https://github.com/acme/meals/pull/7"}
        return {}

    github = FakeConnector(handler)
    result = await module.publish_github.__original_func__(
        input, prototype, "PRD", github_client=github
    )

    assert result.branch == branch
    assert result.url.endswith("/7")
    assert result.reused is False
    push = next(arguments for name, arguments in calls if name == "push_files")
    assert push["files"] == files
    create_pr = next(
        arguments for name, arguments in calls if name == "create_pull_request"
    )
    assert create_pr["draft"] is True
    assert create_pr["base"] == "main"


async def test_github_publish_replays_without_duplicate_writes() -> None:
    input = make_input()
    prototype = make_prototype()
    branch, manifest, _ = module._github_plan(input, prototype, "PRD")
    encoded = base64.b64encode(json.dumps(manifest).encode()).decode()
    calls: list[str] = []

    def handler(name: str, arguments: dict[str, Any]) -> Any:
        calls.append(name)
        if name == "list_branches":
            return [{"name": branch}]
        if name == "get_file_contents":
            return {"content": encoded, "encoding": "base64"}
        if name == "list_pull_requests":
            return [
                {
                    "head": {"ref": branch},
                    "html_url": "https://github.com/acme/meals/pull/7",
                }
            ]
        raise AssertionError(f"unexpected write: {name}")

    result = await module.publish_github.__original_func__(
        input,
        prototype,
        "PRD",
        github_client=FakeConnector(handler),
    )

    assert result.reused is True
    assert calls == ["list_branches", "get_file_contents", "list_pull_requests"]


async def test_space_deployment_rejects_existing_public_repo() -> None:
    calls: list[str] = []

    def handler(name: str, arguments: dict[str, Any]) -> Any:
        calls.append(name)
        return {"visibility": "public"}

    with pytest.raises(ValueError, match="private"):
        await module.deploy_private_space.__original_func__(
            make_input(),
            make_prototype(),
            hf_client=FakeConnector(handler),
        )
    assert calls == ["hub_repo_details"]


async def test_space_deployment_creates_private_repo_and_verifies() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []
    details_calls = 0

    def handler(name: str, arguments: dict[str, Any]) -> Any:
        nonlocal details_calls
        calls.append((name, arguments))
        if name == "hub_repo_details":
            details_calls += 1
            if details_calls == 1:
                return {"error": {"code": "HF_FS_NOT_FOUND"}}
            return {"visibility": "private"}
        return {}

    result = await module.deploy_private_space.__original_func__(
        make_input(),
        make_prototype(),
        hf_client=FakeConnector(handler),
    )

    create = next(arguments for name, arguments in calls if name == "create_repo")
    assert create["visibility"] == "private"
    assert len([name for name, _ in calls if name == "hf_fs_write"]) == len(
        make_prototype().files
    )
    assert result.visibility == "private"
    assert result.reused is False


def test_workflow_is_discovered() -> None:
    discovered = workflows.discover_all_workflows_in_package("worker.workflows")
    assert module.IdeaToProductWorkflow in discovered
