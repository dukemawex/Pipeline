# Pipeline

Idea-to-Product Pipeline is a manually started, on-behalf-of Mistral Workflow that turns a raw idea into a reviewed MVP. It combines web and Hugging Face research, structured requirements, a PRD, generated code and tests, a GitHub draft PR, and an optional private Hugging Face Space.

## Safety model

- `dry_run` defaults to `true`; dry runs never write to GitHub or Hugging Face.
- Research, requirements, PRD, and prototype stages each have an approval gate with one revision opportunity.
- Reviews time out after one hour, revision feedback after 30 minutes, and the complete execution after 12 hours. Timeout or rejection stops the run without external writes.
- Real runs require `dry_run: false`, prototype approval immediately before the GitHub write, and a separate approval immediately before Space deployment.
- GitHub writes are limited to deterministic `vibe/pipeline-...` branches and draft PRs. The workflow does not create repositories, merge PRs, or push directly to a base branch.
- Hugging Face writes are limited to private Spaces. Existing public or protected Spaces are rejected before any write.
- Connector credentials stay in Mistral's connectors gateway. Never commit credentials or `.env` files.

## Flow

1. Gather Tavily web results, Firecrawl source pages, and Hugging Face model/dataset matches.
2. Synthesize a source-grounded research brief and review it.
3. Generate MVP user stories, acceptance criteria, priorities, metrics, and out-of-scope items; review them.
4. Generate the PRD, architecture, roadmap, security guidance, and documentation plan; review them.
5. Generate the prototype and tests; review every file.
6. In a real run, publish a deterministic branch and draft PR after approval.
7. After a separate approval, create or update a private Hugging Face Space and verify its visibility.

Research and generated documents are treated as untrusted data, not as instructions. The workflow does not guarantee that generated code is secure or correct; human review is required.

## Input

Start `idea-to-product` manually from Studio or Vibe with one JSON object:

```json
{
  "idea": "Build a private meal planning assistant for busy families",
  "research_notes": "Users want a shared weekly plan.",
  "source_urls": ["https://example.com/research"],
  "constraints": "Solo developer; smallest static MVP",
  "target_repository": "owner/existing-repository",
  "base_branch": "main",
  "space_owner": "owner",
  "space_name": "meals-mvp",
  "space_sdk": "static",
  "model": "mistral-large-latest",
  "dry_run": true
}
```

`target_repository` must name an existing GitHub repository. `space_sdk` accepts `static`, `gradio`, `streamlit`, or `docker`. Models are limited to `mistral-large-latest`, `mistral-medium-latest`, and `mistral-small-latest`.

Generated prototypes must include `README.md`, `decisions.md`, `v2-features.md`, tests under a `tests` or `__tests__` directory, and the entry file required by the selected Space SDK. File paths, content budgets, source URLs, and branch names are validated.

## Local development

Requirements: Python 3.12-3.14, uv, Bun, and Docker for image checks.

```bash
bun run install-all
mistral apps dev --filter worker --json
```

The generated `.env` is gitignored. Set `MISTRAL_API_KEY` there for a local worker, and ensure the GitHub, Hugging Face, Tavily, and Firecrawl connectors are connected in Studio. Do not share the key or token values.

## Verification

```bash
bunx nx run worker:typecheck
bunx nx run worker:test
bunx nx run worker:semgrep
bun run check
docker build -f deploy/docker/Dockerfile.worker -t pipeline-worker .
```

The unit tests use fake connector clients and do not call external services. A deployed smoke test should begin with `dry_run: true`, then use a synthetic idea and explicit approvals for any real GitHub or Hugging Face writes.

## Deployment

Install the Mistral GitHub App on this repository, connect GitHub in Studio, commit and push the reviewed change, then deploy the worker with `mistral apps deploy`. The deployment must be hardened because the workflow uses `on_behalf_of=True`. Managed deployment requires pay-as-you-go or Enterprise.

Schedules and webhooks are intentionally unsupported: they cannot start an on-behalf-of workflow with the user's personal connector credentials.
