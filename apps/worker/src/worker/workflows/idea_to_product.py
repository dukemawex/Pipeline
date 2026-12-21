from __future__ import annotations

import asyncio
import base64
import json
from datetime import timedelta
from typing import Any

import mistralai.workflows.plugins.mistralai as mistral_plugin
from mistralai import workflows
from mistralai.workflows import Depends
from mistralai.workflows.plugins.mistralai import (
    ChatCompletionRequest,
    SystemMessage,
    UserMessage,
    chat_parse_to_model,
    mistralai_chat_complete,
)
from mistralai.workflows.plugins.mistralai.connectors import (
    ConnectorClient,
    ConnectorToolCallError,
    connector,
    uses_connectors,
)
from pydantic import BaseModel

from worker.pipeline_models import (
    GitHubPublishResult,
    PipelineInput,
    PrototypeArtifact,
    SpaceDeployResult,
)
from worker.pipeline_prompts import (
    PRD_SYSTEM,
    PROTOTYPE_SYSTEM,
    REQUIREMENTS_SYSTEM,
    RESEARCH_SYSTEM,
)

tavily = connector("tavily_6f02")
firecrawl = connector("firecrawl_f667")
github = connector("github_app")
hugging_face = connector("hugging_face_4c3c")
tavily_dependency = Depends(tavily)
firecrawl_dependency = Depends(firecrawl)
github_dependency = Depends(github)
hugging_face_dependency = Depends(hugging_face)


def _unwrap(result: Any) -> Any:
    if not isinstance(result, dict) or not isinstance(result.get("content"), list):
        return result
    texts = [
        item.get("text", "")
        for item in result["content"]
        if isinstance(item, dict) and item.get("type") == "text"
    ]
    if not texts:
        return result
    if len(texts) > 1:
        return texts
    try:
        return json.loads(texts[0])
    except (json.JSONDecodeError, TypeError):
        return texts[0]


def _clip(value: Any, limit: int = 12000) -> str:
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, ensure_ascii=False, default=str)
    if len(text) <= limit:
        return text
    return text[:limit] + "\n[truncated]"


def _items(result: Any) -> list[Any]:
    data = _unwrap(result)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("items", "branches", "pull_requests", "repositories", "results"):
            value = data.get(key)
            if isinstance(value, list):
                return value
    return []


def _request(model: str, system: str, user: str) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model=model,
        messages=[
            SystemMessage(content=system),
            UserMessage(content=user),
        ],
        temperature=0.2,
    )


async def _complete_text(model: str, system: str, user: str) -> str:
    response = await mistralai_chat_complete(_request(model, system, user))
    content = response.choices[0].message.content
    if isinstance(content, str):
        text = content
    else:
        text = "".join(getattr(chunk, "text", "") for chunk in content or [])
    if not text.strip():
        raise ValueError("model returned an empty response")
    return text


async def _complete_model[T: BaseModel](
    model_class: type[T], model: str, system: str, user: str
) -> T:
    return await chat_parse_to_model(model_class, _request(model, system, user))


def _privacy_value(data: Any) -> str | None:
    if isinstance(data, dict):
        visibility = data.get("visibility")
        if isinstance(visibility, str) and visibility.lower() in {
            "private",
            "public",
            "protected",
        }:
            return visibility.lower()
        private = data.get("private")
        if isinstance(private, bool):
            return "private" if private else "public"
        for key in ("repository", "repo", "space", "details", "result", "data"):
            if key in data:
                found = _privacy_value(data[key])
                if found:
                    return found
    elif isinstance(data, list):
        for item in data:
            found = _privacy_value(item)
            if found:
                return found
    return None


def _require_private(data: Any) -> None:
    visibility = _privacy_value(data)
    if visibility != "private":
        raise ValueError(
            f"expected a private Hugging Face Space; found {visibility or 'unknown visibility'}"
        )


def _is_missing_repo(data: Any) -> bool:
    if isinstance(data, dict):
        if data.get("status") == 404 or data.get("status_code") == 404:
            return True
        error = data.get("error")
        if isinstance(error, str) and "not found" in error.lower():
            return True
        if isinstance(error, dict):
            code = str(error.get("code", "")).upper()
            if "NOT_FOUND" in code or error.get("status") == 404:
                return True
        return any(_is_missing_repo(value) for value in data.values())
    if isinstance(data, list):
        return any(_is_missing_repo(item) for item in data)
    return False


def _file_content(data: Any) -> str:
    if isinstance(data, dict):
        content = data.get("content")
        if isinstance(content, str):
            if data.get("encoding") == "base64":
                return base64.b64decode(content).decode("utf-8")
            return content
        for key in ("file", "data", "result"):
            if key in data:
                return _file_content(data[key])
    raise ValueError("GitHub file response did not include content")


def _github_plan(
    input: PipelineInput,
    prototype: PrototypeArtifact,
    prd: str,
) -> tuple[str, dict[str, Any], list[dict[str, str]]]:
    import hashlib

    payload = {
        "idea": input.idea,
        "target_repository": input.target_repository,
        "base_branch": input.base_branch,
        "prd": prd,
        "prototype": prototype.model_dump(mode="json"),
    }
    content_hash = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    branch = f"vibe/pipeline-{content_hash[:12]}"
    manifest = {
        "content_hash": content_hash,
        "files": [file.path for file in prototype.files],
    }
    files = [{"path": file.path, "content": file.content} for file in prototype.files]
    files.append(
        {
            "path": ".pipeline/manifest.json",
            "content": json.dumps(manifest, sort_keys=True),
        }
    )
    return branch, manifest, files


def _prototype_review(prototype: PrototypeArtifact) -> str:
    sections = [f"{prototype.summary}\n"]
    for file in prototype.files:
        sections.append(f"### `{file.path}`\n\n~~~text\n{file.content}\n~~~")
    return "\n\n".join(sections)


def _output(
    text: str,
    input: PipelineInput,
    status: str,
    **extra: Any,
) -> mistral_plugin.ChatAssistantWorkflowOutput:
    return mistral_plugin.ChatAssistantWorkflowOutput(
        content=[mistral_plugin.TextOutput(text=text)],
        structuredContent={"status": status, "dry_run": input.dry_run, **extra},
    )


@workflows.activity(
    name="pipeline-research", start_to_close_timeout=timedelta(minutes=10)
)
async def research_stage(
    input: PipelineInput,
    previous: str = "",
    feedback: str = "",
    tavily_client: ConnectorClient = tavily_dependency,
    firecrawl_client: ConnectorClient = firecrawl_dependency,
    hf_client: ConnectorClient = hugging_face_dependency,
) -> str:
    if previous and feedback:
        user = json.dumps(
            {
                "task": "Revise the research brief using only the supplied evidence",
                "idea": input.idea,
                "previous": previous,
                "feedback": feedback,
            },
            ensure_ascii=False,
        )
        return await _complete_text(input.model, RESEARCH_SYSTEM, user)

    query = " ".join(f"{input.idea} {input.constraints}".split())[:500]
    tavily_result = await tavily_client.call_tool(
        "tavily_search",
        {
            "query": query,
            "max_results": 5,
            "search_depth": "advanced",
            "include_raw_content": False,
        },
    )

    async def scrape(url: str) -> Any:
        try:
            return await firecrawl_client.call_tool(
                "firecrawl_scrape",
                {
                    "url": url,
                    "formats": ["markdown"],
                    "onlyMainContent": True,
                    "objective": "Evaluate market and technical context for a proposed software product",
                },
            )
        except ConnectorToolCallError as exc:
            return {"url": url, "error": f"{type(exc).__name__}: {exc}"}

    scraped = await asyncio.gather(*(scrape(url) for url in input.source_urls))
    hf_query = " ".join(input.idea.split())[:200]
    hf_result = await hf_client.call_tool(
        "hf_fs",
        {
            "operations": [
                {"cmd": "search", "args": ["hf://models", hf_query, "--limit", "5"]},
                {"cmd": "search", "args": ["hf://datasets", hf_query, "--limit", "5"]},
            ]
        },
    )
    context = {
        "idea": input.idea,
        "constraints": input.constraints,
        "user_research_notes": input.research_notes,
        "web_search": _clip(_unwrap(tavily_result)),
        "supplied_sources": [_clip(_unwrap(result)) for result in scraped],
        "hugging_face_models_and_datasets": _clip(_unwrap(hf_result)),
    }
    return await _complete_text(
        input.model,
        RESEARCH_SYSTEM,
        json.dumps(context, ensure_ascii=False, default=str),
    )


@workflows.activity(
    name="pipeline-requirements", start_to_close_timeout=timedelta(minutes=5)
)
async def requirements_stage(
    input: PipelineInput,
    research: str,
    previous: str = "",
    feedback: str = "",
) -> str:
    if previous and feedback:
        payload = {
            "task": "Revise the MVP requirements according to the feedback",
            "previous": previous,
            "feedback": feedback,
            "research": research,
        }
    else:
        payload = {
            "idea": input.idea,
            "constraints": input.constraints,
            "research": research,
        }
    return await _complete_text(
        input.model,
        REQUIREMENTS_SYSTEM,
        json.dumps(payload, ensure_ascii=False),
    )


@workflows.activity(name="pipeline-prd", start_to_close_timeout=timedelta(minutes=5))
async def prd_stage(
    input: PipelineInput,
    research: str,
    requirements: str,
    previous: str = "",
    feedback: str = "",
) -> str:
    if previous and feedback:
        payload = {
            "task": "Revise the PRD according to the feedback",
            "previous": previous,
            "feedback": feedback,
            "research": research,
            "requirements": requirements,
        }
    else:
        payload = {
            "idea": input.idea,
            "constraints": input.constraints,
            "research": research,
            "requirements": requirements,
            "space_sdk": input.space_sdk,
        }
    return await _complete_text(
        input.model,
        PRD_SYSTEM,
        json.dumps(payload, ensure_ascii=False),
    )


@workflows.activity(
    name="pipeline-prototype", start_to_close_timeout=timedelta(minutes=10)
)
async def prototype_stage(
    input: PipelineInput,
    prd: str,
    previous: PrototypeArtifact | None = None,
    feedback: str = "",
) -> PrototypeArtifact:
    if previous and feedback:
        payload = {
            "task": "Revise the prototype according to the feedback",
            "previous": previous.model_dump(mode="json"),
            "feedback": feedback,
            "prd": prd,
            "space_sdk": input.space_sdk,
        }
    else:
        payload = {
            "prd": prd,
            "constraints": input.constraints,
            "space_sdk": input.space_sdk,
        }
    artifact = await _complete_model(
        PrototypeArtifact,
        input.model,
        PROTOTYPE_SYSTEM,
        json.dumps(payload, ensure_ascii=False),
    )
    artifact.validate_for_sdk(input.space_sdk)
    return artifact


@workflows.activity(
    name="pipeline-publish-github",
    start_to_close_timeout=timedelta(minutes=5),
    retry_policy_max_attempts=1,
)
async def publish_github(
    input: PipelineInput,
    prototype: PrototypeArtifact,
    prd: str,
    github_client: ConnectorClient = github_dependency,
) -> GitHubPublishResult:
    branch, manifest, files = _github_plan(input, prototype, prd)
    branches = _items(
        await github_client.call_tool(
            "list_branches",
            {"owner": input.owner, "repo": input.repo, "perPage": 100},
        )
    )
    branch_exists = any(
        isinstance(item, dict)
        and (item.get("name") == branch or item.get("ref") == branch)
        for item in branches
    )
    pushed = False
    if branch_exists:
        existing = _unwrap(
            await github_client.call_tool(
                "get_file_contents",
                {
                    "owner": input.owner,
                    "repo": input.repo,
                    "path": ".pipeline/manifest.json",
                    "ref": branch,
                },
            )
        )
        existing_manifest = json.loads(_file_content(existing))
        if existing_manifest.get("content_hash") != manifest["content_hash"]:
            raise ValueError(
                "deterministic GitHub branch exists with different content"
            )
    else:
        await github_client.call_tool(
            "create_branch",
            {
                "owner": input.owner,
                "repo": input.repo,
                "branch": branch,
                "from_branch": input.base_branch,
            },
        )

    if not branch_exists:
        await github_client.call_tool(
            "push_files",
            {
                "owner": input.owner,
                "repo": input.repo,
                "branch": branch,
                "files": files,
                "message": "Generate MVP with Idea-to-Product Pipeline",
            },
        )
        pushed = True

    pull_requests = _items(
        await github_client.call_tool(
            "list_pull_requests",
            {
                "owner": input.owner,
                "repo": input.repo,
                "head": f"{input.owner}:{branch}",
                "state": "open",
                "perPage": 100,
                "fields": ["number", "html_url", "head", "draft"],
            },
        )
    )
    existing_pr = next(
        (
            item
            for item in pull_requests
            if isinstance(item, dict)
            and isinstance(item.get("head"), dict)
            and item["head"].get("ref") == branch
        ),
        None,
    )
    if existing_pr is not None:
        url = existing_pr.get("html_url")
        if not isinstance(url, str):
            raise ValueError("existing pull request did not include a URL")
        return GitHubPublishResult(branch=branch, url=url, reused=not pushed)

    title = "Pipeline MVP: " + " ".join(input.idea.split())[:80]
    body = (
        f"## Summary\n- {prototype.summary}\n\n"
        "## Verification\n- Generated tests are included; human review is required.\n\n"
        f"## PRD\n\n{_clip(prd, 20000)}"
    )
    created = _unwrap(
        await github_client.call_tool(
            "create_pull_request",
            {
                "owner": input.owner,
                "repo": input.repo,
                "title": title,
                "head": branch,
                "base": input.base_branch,
                "body": body,
                "draft": True,
                "maintainer_can_modify": False,
            },
        )
    )
    if not isinstance(created, dict) or not isinstance(created.get("html_url"), str):
        raise TypeError("created pull request did not include a URL")
    return GitHubPublishResult(branch=branch, url=created["html_url"], reused=False)


@workflows.activity(
    name="pipeline-deploy-space",
    start_to_close_timeout=timedelta(minutes=10),
    retry_policy_max_attempts=1,
)
async def deploy_private_space(
    input: PipelineInput,
    prototype: PrototypeArtifact,
    hf_client: ConnectorClient = hugging_face_dependency,
) -> SpaceDeployResult:
    repo_id = f"{input.space_owner}/{input.space_name}"
    uri = f"hf://spaces/{repo_id}"
    existing: Any = None
    try:
        existing = _unwrap(
            await hf_client.call_tool(
                "hub_repo_details",
                {
                    "repo_ids": [repo_id],
                    "repo_type": "space",
                    "operations": ["overview"],
                },
            )
        )
    except ConnectorToolCallError:
        existing = None

    if _is_missing_repo(existing):
        existing = None

    reused = existing is not None
    if reused:
        _require_private(existing)
    else:
        await hf_client.call_tool(
            "create_repo",
            {
                "uri": uri,
                "visibility": "private",
                "sdk": input.space_sdk,
            },
        )

    for file in prototype.files:
        await hf_client.call_tool(
            "hf_fs_write",
            {
                "cmd": "put",
                "args": [f"{uri}/{file.path}", "-m", f"Pipeline MVP: {file.path}"],
                "content": file.content,
            },
        )

    verified = _unwrap(
        await hf_client.call_tool(
            "hub_repo_details",
            {
                "repo_ids": [repo_id],
                "repo_type": "space",
                "operations": ["overview"],
            },
        )
    )
    _require_private(verified)
    return SpaceDeployResult(
        url=f"https://huggingface.co/spaces/{repo_id}",
        visibility="private",
        reused=reused,
    )


@workflows.workflow.define(
    name="idea-to-product",
    on_behalf_of=True,
    execution_timeout=timedelta(hours=12),
)
@uses_connectors(tavily, firecrawl, github, hugging_face)
class IdeaToProductWorkflow(workflows.InteractiveWorkflow):
    async def _review(self, stage: str, content: str) -> tuple[str, str]:
        await mistral_plugin.send_assistant_message(f"## {stage}\n\n{content}")
        try:
            decision = await self.wait_for_input(
                mistral_plugin.ConfirmationInput(
                    options=[
                        ("approve", "Approve"),
                        ("revise", "Request changes"),
                        ("stop", "Stop"),
                    ],
                    description=f"Review {stage}. Approve, request changes, or stop without external writes.",
                ),
                label=f"Review {stage}",
                timeout=timedelta(hours=1),
            )
            if decision.choice != "revise":
                return decision.choice, ""
            response = await self.wait_for_input(
                mistral_plugin.ChatInput(prompt="Describe the changes you need."),
                label=f"Revision feedback for {stage}",
                timeout=timedelta(minutes=30),
            )
        except TimeoutError:
            return "stop", ""
        feedback = "\n".join(
            chunk.text for chunk in response.message if getattr(chunk, "text", None)
        ).strip()
        if not feedback:
            return "stop", ""
        return "revise", feedback

    async def _confirm(self, stage: str, content: str) -> bool:
        await mistral_plugin.send_assistant_message(f"## {stage}\n\n{content}")
        try:
            confirmation = await self.wait_for_input(
                mistral_plugin.AcceptDeclineConfirmation(
                    description=f"Approve {stage}? This performs external writes.",
                    accept_label="Approve external writes",
                    decline_label="Stop",
                ),
                label=stage,
                timeout=timedelta(hours=1),
            )
        except TimeoutError:
            return False
        return mistral_plugin.is_accepted(confirmation)

    @workflows.workflow.entrypoint
    async def run(
        self,
        input: PipelineInput,
    ) -> mistral_plugin.ChatAssistantWorkflowOutput:
        research = await research_stage(input)
        for attempt in range(2):
            decision, feedback = await self._review("Research synthesis", research)
            if decision == "approve":
                break
            if decision == "stop" or attempt == 1:
                return _output(
                    "Stopped during research review; no external writes occurred.",
                    input,
                    "rejected",
                    stage="research",
                )
            research = await research_stage(input, research, feedback)

        requirements = await requirements_stage(input, research)
        for attempt in range(2):
            decision, feedback = await self._review("MVP requirements", requirements)
            if decision == "approve":
                break
            if decision == "stop" or attempt == 1:
                return _output(
                    "Stopped during requirements review; no external writes occurred.",
                    input,
                    "rejected",
                    stage="requirements",
                )
            requirements = await requirements_stage(
                input, research, requirements, feedback
            )

        prd = await prd_stage(input, research, requirements)
        for attempt in range(2):
            decision, feedback = await self._review("PRD and technical plan", prd)
            if decision == "approve":
                break
            if decision == "stop" or attempt == 1:
                return _output(
                    "Stopped during PRD review; no external writes occurred.",
                    input,
                    "rejected",
                    stage="prd",
                )
            prd = await prd_stage(input, research, requirements, prd, feedback)

        prototype = await prototype_stage(input, prd)
        for attempt in range(2):
            decision, feedback = await self._review(
                "Prototype", _prototype_review(prototype)
            )
            if decision == "approve":
                break
            if decision == "stop" or attempt == 1:
                return _output(
                    "Stopped during prototype review; no external writes occurred.",
                    input,
                    "rejected",
                    stage="prototype",
                )
            prototype = await prototype_stage(input, prd, prototype, feedback)

        if input.dry_run:
            return _output(
                "Dry run complete. No external writes occurred. Start a new run with dry_run=false to request publication approvals.",
                input,
                "dry_run",
                stage="complete",
                files=[file.path for file in prototype.files],
            )

        published = await publish_github(input, prototype, prd)
        deployment_approved = await self._confirm(
            "Private Hugging Face deployment",
            f"Draft PR: {published.url}\n\nCreate or update the private Space `hf://spaces/{input.space_owner}/{input.space_name}` with the approved prototype files.",
        )
        if not deployment_approved:
            return _output(
                f"Draft PR created at {published.url}. Private Space deployment was declined.",
                input,
                "deployment_declined",
                pr_url=published.url,
                branch=published.branch,
            )

        space = await deploy_private_space(input, prototype)
        return _output(
            f"MVP published for review.\n\nDraft PR: {published.url}\nPrivate Space: {space.url}",
            input,
            "completed",
            pr_url=published.url,
            space_url=space.url,
            branch=published.branch,
            space_visibility=space.visibility,
        )
