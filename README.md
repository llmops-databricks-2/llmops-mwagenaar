# Polderbot

Polderbot is a work-in-progress Databricks project for a public governance
document assistant for Wetterskip Fryslân. It aims to make reliable information
easier to find without manually reviewing large numbers of meeting documents and
attachments.

The intended data source is public OpenBesluitvorming/Notubiz data: meetings,
agendas, agenda items, and related documents. The project stores document text
alongside metadata such as meeting dates and titles, agenda item titles,
document titles, and source URLs.

The initial goal is a small proof of concept, for example around 10 documents,
with document search, metadata filtering, and an agent that retrieves relevant
fragments and answers using only those sources, with citations. Example questions:

- Which documents discussed water safety in 2025?
- Summarise the proposal for agenda item X.
- In which meetings was water-level management discussed?

The agent retrieves conversation history, selects the document search and
Genie tools as needed, and answers through the configured model. Reusing a
`session_id` resumes a conversation stored in Lakebase.

```mermaid
flowchart LR
    A[User message and session ID] --> B[Load Lakebase history]
    B --> C{Model}
    C -->|Document content| D[Hybrid search]
    C -->|Structured question| E[Genie through MCP]
    D --> F[Execute tools and save results]
    E --> F
    C -->|Direct answer| G[Return and save answer]
    F --> C
```

## First deployment

The Genie space requires the documents metadata table to exist before the full
bundle can be deployed. Bootstrap the development environment by deploying and
running the ingestion job first:

```powershell
databricks bundle deploy --select jobs.ingestion
databricks bundle run ingestion
databricks bundle deploy
```

The ingestion job creates the table only when it finds documents. The deploying
identity must also have access to the table and the Genie SQL warehouse.

## Jobs and tasks

The Databricks Asset Bundle in [databricks.yml](databricks.yml) defines
development (`dev`), acceptance (`acc`), and production (`prd`) targets.
The jobs are:

### Document processing

The [document processing job](resources/document_processing.job.yml) runs these
tasks in order:

1. **`ingest`** retrieves meeting documents and their context from
   OpenBesluitvorming and stores the API-provided Markdown and metadata in a
   Delta table. The `meeting_limit` job parameter defaults to one meeting, not
   a fixed number of documents.
2. **`embed_documents`** chunks the ingested documents and generates embeddings,
   storing the chunks in a Delta table.
3. **`sync_document_chunks`** creates or refreshes a Lakebase synced table for
   the chunks and ensures search indexes are available.

### Hybrid search

The [hybrid search job](resources/hybrid_search.job.yml) runs a separate
notebook demonstrating document search, Genie and Lakebase conversation memory.
The bundle supplies the Genie space ID; set the `genie_space_id` widget when
running interactively. The notebook's execution identity needs permission to
read the `databricks_client_id` and `databricks_client_secret` Unity Catalog
secrets in the project schema. Lakebase memory uses those service principal
credentials; the principal needs Lakebase access and permission to create and
use the session messages table.

After the example conversations, the notebook evaluates the agent using the
configured judge endpoint and logs the results to the MLflow experiment.
The job passes its run ID to the notebook, which adds it to each agent trace as
`job_run_id` metadata. Interactive runs omit it when the widget is empty.

The document search tool uses the environment's synced chunks table and
supports inclusive, timezone-aware `document_date_from` and `document_date_to`
bounds. These filter on the date a document was last discussed and exclude
undated documents when a bound is supplied.

### Evaluate and deploy the Databricks App

The [`evaluate_deploy_app` notebook](resources/deployment_notebooks/evaluate_deploy_app.py)
validates and deploys the App after bundle resource deployment. It evaluates the
agent in MLflow, grants the App identity access to its Unity Catalog secrets,
grants the runtime identity access to trace tables, and deploys the uploaded
source. It then exchanges an OAuth token and sends a smoke-test request through
the Responses API; anything other than HTTP 200 fails the job.

The notebook stops the App afterwards to avoid course compute costs. The job is
defined in [`evaluate_deploy_app.yml`](resources/evaluate_deploy_app.yml) and
receives the target, source path, Genie space ID, Git SHA, and branch.

## Databricks App

[`agent_app.yml`](resources/agent_app.yml) defines an MLflow AgentServer
Databricks App named `agent-polderbot-${bundle.target}`. It starts with
`uv run start-server` and exposes non-streaming and streaming Responses API
handlers.

At startup, the App selects the target from `POLDERBOT_ENV`, reads runtime
service principal credentials from Unity Catalog, and initializes and caches
the target agent. The bundle configures MLflow, application permissions, and
OpenTelemetry tables. `GIT_SHA` and `GIT_BRANCH` record the deployed revision.

## CI/CD

[`ci.yml`](.github/workflows/ci.yml) runs with read-only permissions for pull
requests, manual dispatches, and CD calls. It installs the frozen dependencies,
runs pre-commit checks, and executes pytest.

[`cd.yml`](.github/workflows/cd.yml) runs on pushes to `main` and manual
dispatches in this order: `CI -> acc -> prd`. Acceptance and production use
[`deploy-environment.yml`](.github/workflows/deploy-environment.yml) workflow.
The `acc` and `prd` GitHub environments provide `DATABRICKS_HOST` and
`DATABRICKS_CLIENT_ID`; deployment authenticates with GitHub OIDC, deploys the
bundle, and runs `evaluate_deploy_app`. The `prd` job waits for its required
reviewers after acceptance succeeds.

Git SHA and branch values are passed to the bundle for release traceability.
Deployments are serialized by the `databricks-release` concurrency group.

## Status

This is an example project for the LLMOps with Databricks course. It takes
shortcuts for learning purposes, is not finished, and is not production-ready.
The ingestion, embedding, synchronization, and example search code are present,
along with a deployable Databricks App and a smoke-tested release workflow.
Grounded answers with citations and the complete metadata-filtering experience
remain goals.
