# Databricks notebook source
"""Run an agent conversation using document search, Genie, and Lakebase memory."""

# COMMAND ----------

import asyncio
import os
from uuid import uuid4

import mlflow
import nest_asyncio
from databricks.sdk import WorkspaceClient
from databricks.sdk.runtime import dbutils
from loguru import logger
from mlflow.types.agent import ChatContext
from mlflow.types.responses import ResponsesAgentRequest

from polderbot.agent import PolderAgent, remove_conversation_id_from_span
from polderbot.config import load_config
from polderbot.evaluation import evaluate_agent
from polderbot.memory import LakebaseMemory
from polderbot.synced_tables import get_document_chunks_synced_table_name
from polderbot.tools import create_mcp_tools, create_search_documents_tool
from polderbot.vector_search import LakebasePgVectorManager

nest_asyncio.apply()

# COMMAND ----------

_MAX_TOOL_ROUNDS = 5

dbutils.widgets.text("env", "dev")
dbutils.widgets.text("genie_space_id", "")
dbutils.widgets.text("job_run_id", "")
env = dbutils.widgets.get("env")
genie_space_id = dbutils.widgets.get("genie_space_id").strip()

# COMMAND ----------

cfg = load_config("../../project_config.yml", env=env)
workspace = WorkspaceClient()
pgvector = LakebasePgVectorManager(
    config=cfg,
    workspace=workspace,
    synced_table_name=get_document_chunks_synced_table_name(cfg, env),
)

# COMMAND ----------
genie_url = f"{workspace.config.host.rstrip('/')}/api/2.0/mcp/genie/{genie_space_id}"
genie_tools = asyncio.run(create_mcp_tools(workspace, [genie_url]))

if not genie_tools:
    raise RuntimeError("The Genie MCP server did not provide any tools.")

all_tools = [create_search_documents_tool(pgvector), *genie_tools]
mlflow.set_experiment(cfg.experiment_path)
mlflow.tracing.configure(span_processors=[remove_conversation_id_from_span])  # type: ignore

client_id = dbutils.secrets.get(catalog=cfg.catalog, schema=cfg.schema, key="databricks_client_id")  # type: ignore
client_secret = dbutils.secrets.get(catalog=cfg.catalog, schema=cfg.schema, key="databricks_client_secret")  # type: ignore
os.environ["LAKEBASE_SP_CLIENT_ID"] = client_id
os.environ["LAKEBASE_SP_CLIENT_SECRET"] = client_secret
os.environ["LAKEBASE_SP_HOST"] = workspace.config.host
os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = cfg.warehouse_id
memory = LakebaseMemory(project_id=cfg.lakebase_project_id, workspace=workspace)
memory.ensure_schema()
job_run_id = dbutils.widgets.get("job_run_id").strip()
agent = PolderAgent(
    workspace=workspace,
    llm_endpoint=cfg.llm_endpoint,
    tools=all_tools,
    memory=memory,
    max_tool_rounds=_MAX_TOOL_ROUNDS,
    trace_metadata={"job_run_id": job_run_id} if job_run_id else None,
)

# COMMAND ----------
conversation_id = str(uuid4())
response = agent.predict(
    ResponsesAgentRequest(
        input=[
            {
                "role": "user",
                "content": "What is the current status of Elahuizen according to the meeting documents?",
            }
        ],
        context=ChatContext(conversation_id=conversation_id),
    )
)
logger.info(response)

# COMMAND ----------

follow_up_response = agent.predict(
    ResponsesAgentRequest(
        input=[{"role": "user", "content": "What was my previous question?"}],
        context=ChatContext(conversation_id=conversation_id),
    )
)
logger.info(follow_up_response)

# COMMAND ----------

genie_tools_response = agent.predict(
    ResponsesAgentRequest(
        input=[
            {
                "role": "user",
                "content": (
                    "How many documents are available in total? "
                    "Query the genie space for this information."
                ),
            }
        ],
        context=ChatContext(conversation_id=conversation_id),
    )
)
logger.info(genie_tools_response)

# COMMAND ----------

new_conversation_id = str(uuid4())
new_conversation_response = agent.predict(
    ResponsesAgentRequest(
        input=[{"role": "user", "content": "What was my previous question?"}],
        context=ChatContext(conversation_id=new_conversation_id),
    )
)
logger.info(new_conversation_response)

# COMMAND ----------

evaluation_results = evaluate_agent(agent, cfg.judge_endpoint)
evaluation_results  # type: ignore # noqa: B018
