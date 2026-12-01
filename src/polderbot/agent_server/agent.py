"""MLflow AgentServer handlers for the Databricks App deployment."""

import os
from collections.abc import Iterator
from functools import cache

from databricks.sdk import WorkspaceClient

from polderbot.agent_server.auth import setup_auth
from polderbot.config import ProjectConfig

env = os.getenv("POLDERBOT_ENV", "dev")
cfg = ProjectConfig.from_yaml("project_config.yml", env=env)
setup_auth(cfg)

if os.getenv("GENIE_SPACE_ID"):
    cfg.genie_space_id = os.environ["GENIE_SPACE_ID"]

import mlflow  # noqa: E402
from mlflow.genai.agent_server import invoke, stream  # noqa: E402
from mlflow.types.responses import (  # noqa: E402
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)

from polderbot.agent import PolderAgent, get_default_polderagent  # noqa: E402

mlflow.set_tracking_uri("databricks")
mlflow.set_experiment(cfg.experiment_name)


@cache
def get_agent() -> PolderAgent:
    """Initialize and cache the default agent on first request."""
    return get_default_polderagent(cfg=cfg, workspace=WorkspaceClient(), env=env)


@invoke()
def invoke_handler(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    """Handle non-streaming Responses API requests.

    Args:
        request: Responses Agent request to process.

    Returns:
        The completed agent response.

    """
    return get_agent().predict(request)


@stream()
def stream_handler(request: ResponsesAgentRequest) -> Iterator[ResponsesAgentStreamEvent]:
    """Stream Responses API events from the existing agent implementation.

    Args:
        request: Responses Agent request to process.

    Yields:
        Completed events produced by the agent.

    """
    yield from get_agent().predict_stream(request)
