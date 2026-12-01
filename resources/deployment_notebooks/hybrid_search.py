# Databricks notebook source
"""Run an agent conversation using document search, Genie, and Lakebase memory."""

# COMMAND ----------

from uuid import uuid4

from databricks.sdk import WorkspaceClient
from databricks.sdk.runtime import dbutils
from loguru import logger
from mlflow.types.agent import ChatContext
from mlflow.types.responses import ResponsesAgentRequest
from mlflow.types.responses_helpers import Message

from polderbot.agent import get_default_polderagent
from polderbot.config import load_config
from polderbot.evaluation import evaluate_agent, initialize_mlflow_experiment

# COMMAND ----------

dbutils.widgets.text("env", "dev")
dbutils.widgets.text("genie_space_id", "")
dbutils.widgets.text("job_run_id", "")
env = dbutils.widgets.get("env")
genie_space_id = dbutils.widgets.get("genie_space_id").strip()
if not genie_space_id:
    raise ValueError("Configure genie_space_id before creating the default Polderbot agent")

# COMMAND ----------

cfg = load_config("../../project_config.yml", env=env)
cfg.genie_space_id = genie_space_id
workspace = WorkspaceClient()

# COMMAND ----------
initialize_mlflow_experiment(cfg)
job_run_id = dbutils.widgets.get("job_run_id").strip()
agent = get_default_polderagent(
    cfg=cfg,
    workspace=workspace,
    env=env,
    trace_metadata={"job_run_id": job_run_id} if job_run_id else None,
)

# COMMAND ----------
conversation_id = str(uuid4())
response = agent.predict(
    ResponsesAgentRequest(
        input=[
            Message(
                role="user",
                content="What is the current status of Elahuizen according to the meeting documents?",
            )
        ],
        context=ChatContext(conversation_id=conversation_id),
    )
)
logger.info(response)

# COMMAND ----------

follow_up_response = agent.predict(
    ResponsesAgentRequest(
        input=[Message(role="user", content="What was my previous question?")],
        context=ChatContext(conversation_id=conversation_id),
    )
)
logger.info(follow_up_response)

# COMMAND ----------

genie_tools_response = agent.predict(
    ResponsesAgentRequest(
        input=[
            Message(
                role="user",
                content=(
                    "How many documents are available in total? "
                    "Query the genie space for this information."
                ),
            )
        ],
        context=ChatContext(conversation_id=conversation_id),
    )
)
logger.info(genie_tools_response)

# COMMAND ----------

new_conversation_id = str(uuid4())
new_conversation_response = agent.predict(
    ResponsesAgentRequest(
        input=[Message(role="user", content="What was my previous question?")],
        context=ChatContext(conversation_id=new_conversation_id),
    )
)
logger.info(new_conversation_response)

# COMMAND ----------

evaluation_results = evaluate_agent(agent, cfg.judge_endpoint)
evaluation_results  # type: ignore # noqa: B018
