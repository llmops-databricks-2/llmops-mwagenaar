"""Minimal agent using an OpenAI-compatible Databricks endpoint."""

import json
from collections.abc import Generator
from typing import Any, Protocol, cast
from uuid import uuid4

import mlflow
from databricks.sdk import WorkspaceClient
from mlflow.entities import SpanType
from mlflow.entities.span import LiveSpan
from mlflow.pyfunc.model import ResponsesAgent
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)
from mlflow.types.responses_helpers import OutputItem
from openai import OpenAI, omit
from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageParam
from openai.types.chat.chat_completion_message_function_tool_call_param import (
    ChatCompletionMessageFunctionToolCallParam,
)

from polderbot.tools import ToolInfo

_TOKEN_LIFETIME_SECONDS = 1200
_DEFAULT_MAX_TOOL_ROUNDS = 5
_DEFAULT_SYSTEM_PROMPT = (
    "You are an assistant for meetings and documents from Wetterskip Fryslân. "
    "Use the available tools to answer questions and cite your sources."
)
_FINAL_ANSWER_INSTRUCTION = (
    "No more tools are available. Answer the user's question using the information already gathered. "
    "If the information is insufficient, say so."
)


def get_response_text(response: ResponsesAgentResponse) -> str:
    """Extract assistant text from a Responses agent response.

    Args:
        response: Response whose message output items should be read.

    Returns:
        The concatenated assistant output text.

    """
    text_parts: list[str] = []
    for item in response.output:
        item_data = item.model_dump()
        if item_data.get("type") != "message":
            continue

        for content in item_data.get("content", []):
            content_data = content
            if not isinstance(content_data, dict):
                continue
            if content_data.get("type") == "output_text":
                text = content_data.get("text")
                if isinstance(text, str):
                    text_parts.append(text)

    return "".join(text_parts)


def remove_conversation_id_from_span(span: LiveSpan) -> None:
    """Remove conversation IDs from captured span inputs before export.

    Args:
        span: Span to filter.

    """
    inputs = span.inputs
    if isinstance(inputs, dict):
        span.set_inputs(
            {key: _remove_conversation_ids(value) for key, value in inputs.items() if key != "conversation_id"}
        )


class MessageStore(Protocol):
    """Append and retrieve JSON-compatible messages for a session."""

    def load_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        """Load a session's messages in order."""
        ...

    def save_messages(
        self,
        conversation_id: str,
        messages: list[dict[str, Any]],
    ) -> None:
        """Append new messages to a session."""
        ...


class PolderAgent(ResponsesAgent):
    """Call a chat model and execute its requested function tools."""

    def __init__(
        self,
        workspace: WorkspaceClient,
        llm_endpoint: str,
        system_prompt: str = _DEFAULT_SYSTEM_PROMPT,
        tools: list[ToolInfo] | None = None,
        memory: MessageStore | None = None,
        max_tool_rounds: int = _DEFAULT_MAX_TOOL_ROUNDS,
        trace_metadata: dict[str, str] | None = None,
    ) -> None:
        """Create an agent using the supplied workspace.

        Args:
            workspace: Authenticated Databricks workspace client.
            llm_endpoint: AI Gateway model service name.
            system_prompt: Instructions sent with each conversation.
            tools: Optional tools the model can call.
            memory: Optional message store for session-based conversations.
            max_tool_rounds: Maximum tool rounds per user message.
            trace_metadata: Optional metadata to attach to each agent trace.

        Raises:
            ValueError: If max_tool_rounds is negative.

        """
        if max_tool_rounds < 0:
            raise ValueError("max_tool_rounds must be non-negative.")

        token = workspace.tokens.create(lifetime_seconds=_TOKEN_LIFETIME_SECONDS).token_value

        self.llm_endpoint = llm_endpoint
        self.system_prompt = system_prompt
        self.memory = memory
        self.max_tool_rounds = max_tool_rounds
        self.trace_metadata = dict(trace_metadata) if trace_metadata is not None else None
        self.tools = {tool.name: tool for tool in tools or []}
        self.tool_specs = [tool.spec for tool in self.tools.values()]

        base_url = f"{workspace.config.host.rstrip('/')}/ai-gateway/mlflow/v1"
        self.client = OpenAI(api_key=token, base_url=base_url)

    @mlflow.trace(name="predict", span_type=SpanType.AGENT)
    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        """Generate a Responses Agent result for an MLflow model request.

        Pass ``request.context.conversation_id`` to continue a conversation
        using configured memory. A new conversation ID is generated for each
        request when none is supplied. Repeated history at the boundary between
        stored messages and request input is not appended or persisted again.

        Args:
            request: Responses Agent request containing input items and optional
                conversation context.

        Returns:
            The completed response, including tool events and the final message.

        """
        try:
            response = self._create_prediction_response(request)
            return ResponsesAgentResponse(
                output=response.output,
                custom_outputs=request.custom_inputs,
            )
        finally:
            mlflow.flush_trace_async_logging()

    def predict_stream(
        self,
        request: ResponsesAgentRequest,
    ) -> Generator[ResponsesAgentStreamEvent, None, None]:
        """Yield completed Responses Agent output items for an MLflow request.

        Pass ``request.context.conversation_id`` to continue a conversation
        using configured memory. A new conversation ID is generated for each
        request when none is supplied. Repeated history at the boundary between
        stored messages and request input is not appended or persisted again.

        Args:
            request: Responses Agent request containing input items and optional
                conversation context.

        Yields:
            Completed output-item events for model tool calls, tool results, and
            the final assistant message.

        """
        try:
            yield from self._create_prediction_stream_events(request)
        finally:
            mlflow.flush_trace_async_logging()

    @mlflow.trace(name="predict_stream", span_type=SpanType.AGENT)
    def _create_prediction_stream_events(
        self,
        request: ResponsesAgentRequest,
    ) -> list[ResponsesAgentStreamEvent]:
        """Create all completed output-item events inside a tracing span.

        Args:
            request: Responses Agent request to process.

        Returns:
            Completed output-item events produced by the agent.

        """
        response = self._create_prediction_response(request)
        return [
            ResponsesAgentStreamEvent.model_validate({"type": "response.output_item.done", "item": item})
            for item in response.output
        ]

    def _create_prediction_response(
        self,
        request: ResponsesAgentRequest,
    ) -> ResponsesAgentResponse:
        """Generate an agent response from an MLflow request.

        Args:
            request: Responses Agent request to process.

        Returns:
            Generated output items.

        Raises:
            ValueError: If the session ID is not a string.

        """
        conversation_id = request.context.conversation_id if request.context is not None else None
        if conversation_id is not None and not conversation_id.strip():
            raise ValueError("context.conversation_id must not be empty.")

        request_messages = cast(
            list[ChatCompletionMessageParam],
            self.prep_msgs_for_cc_llm(request.input),
        )
        return self._generate_response(
            request_messages,
            conversation_id=conversation_id,
        )

    def _generate_response(
        self,
        request_messages: list[ChatCompletionMessageParam],
        *,
        conversation_id: str | None,
    ) -> ResponsesAgentResponse:
        """Run the conversation loop for one or more request messages.

        Args:
            request_messages: New Responses Agent input converted to chat messages.
            conversation_id: Conversation to continue, or None to create a new one.

        Returns:
            A Responses Agent response containing the final answer and tool events.

        Raises:
            ValueError: If a conversation has no store or a tool call is unsupported.
            RuntimeError: If the model provides no text or requests tools when disabled.

        """
        if conversation_id is not None and self.memory is None:
            raise ValueError("A message store is required for a conversation")

        if conversation_id is None:
            conversation_id = str(uuid4())

        mlflow.update_current_trace(
            session_id=conversation_id,
            metadata=self.trace_metadata,
        )

        messages = self._initialize_messages(
            request_messages,
            conversation_id=conversation_id,
        )
        output_items: list[OutputItem] = []

        for _ in range(self.max_tool_rounds):
            answer, iteration_items = self._run_iteration(
                messages,
                conversation_id,
                allow_tools=True,
            )
            output_items.extend(iteration_items)

            if answer is not None:
                return ResponsesAgentResponse(output=output_items)

        final_messages: list[ChatCompletionMessageParam] = [
            *messages,
            {"role": "system", "content": _FINAL_ANSWER_INSTRUCTION},
        ]
        answer, iteration_items = self._run_iteration(
            final_messages,
            conversation_id,
            allow_tools=False,
        )
        output_items.extend(iteration_items)
        if answer is None:
            raise RuntimeError("Model did not provide a final answer.")
        return ResponsesAgentResponse(output=output_items)

    @mlflow.trace(name="prepare_conversation", span_type=SpanType.MEMORY)
    def _initialize_messages(
        self,
        request_messages: list[ChatCompletionMessageParam],
        *,
        conversation_id: str,
    ) -> list[ChatCompletionMessageParam]:
        """Load prior conversation history and append the incoming user message.

        Args:
            request_messages: Converted request messages to merge with history.
            conversation_id: Conversation to load from and persist to when configured.

        Returns:
            The initialized message list including system prompt and user turn.

        """
        if self.memory is not None:
            previous = cast(
                list[ChatCompletionMessageParam],
                self.memory.load_messages(conversation_id),
            )
        else:
            previous = []

        system_prompt = (
            f"{self.system_prompt}\n"
            f"Use at most {self.max_tool_rounds} tool rounds, then answer using the information gathered. "
            "If the information is insufficient, say so."
        )
        messages: list[ChatCompletionMessageParam] = [{"role": "system", "content": system_prompt}, *previous]
        overlap = self._find_history_overlap(previous, request_messages)
        for request_message in request_messages[overlap:]:
            self._append_message(
                messages,
                request_message,
                conversation_id,
            )

        return messages

    @mlflow.trace(name="execute_round", span_type=SpanType.CHAIN)
    def _run_iteration(
        self,
        messages: list[ChatCompletionMessageParam],
        conversation_id: str,
        *,
        allow_tools: bool,
    ) -> tuple[str | None, list[OutputItem]]:
        """Execute one model call and any requested function tools.

        Args:
            messages: Conversation messages updated in place.
            conversation_id: Conversation ID for persisting new messages.
            allow_tools: Whether this model call may request tools.

        Returns:
            The final text answer, or None when tools were executed, and all
            output items produced by this iteration.

        Raises:
            ValueError: If the model requests an unsupported tool call type.
            RuntimeError: If the model returns neither tool calls nor text, or
                requests tools when they are disabled.

        """
        assistant_message = self._call_model(messages, allow_tools=allow_tools)
        output_items: list[OutputItem] = []

        if not assistant_message.tool_calls:
            if assistant_message.content is None:
                raise RuntimeError("Model did not provide a final answer.")

            self._append_message(
                messages,
                {"role": "assistant", "content": assistant_message.content},
                conversation_id,
            )
            output_items.append(
                OutputItem.model_validate(self.create_text_output_item(assistant_message.content, str(uuid4())))
            )
            return assistant_message.content, output_items

        if not allow_tools:
            raise RuntimeError("Model requested tools when tools were disabled.")

        calls: list[ChatCompletionMessageFunctionToolCallParam] = []

        for tool_call in assistant_message.tool_calls:
            if tool_call.type != "function":
                raise ValueError(f"Unsupported tool call type: {tool_call.type}")

            calls.append(
                {
                    "id": tool_call.id,
                    "type": "function",
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments,
                    },
                }
            )
            output_items.append(
                OutputItem.model_validate(
                    self.create_function_call_item(
                        id=tool_call.id,
                        call_id=tool_call.id,
                        name=tool_call.function.name,
                        arguments=tool_call.function.arguments,
                    )
                )
            )
        self._append_message(
            messages,
            {"role": "assistant", "content": assistant_message.content, "tool_calls": calls},
            conversation_id,
        )

        for call in calls:
            result = self._execute_tool(call["function"]["name"], call["function"]["arguments"])
            self._append_message(
                messages,
                {"role": "tool", "tool_call_id": call["id"], "content": result},
                conversation_id,
            )
            output_items.append(OutputItem.model_validate(self.create_function_call_output_item(call["id"], result)))

        return None, output_items

    @mlflow.trace(name="chat_completion", span_type=SpanType.CHAT_MODEL)
    def _call_model(self, messages: list[ChatCompletionMessageParam], *, allow_tools: bool) -> ChatCompletionMessage:
        """Request the next assistant message from the chat model.

        Args:
            messages: Full conversation history to send to the model.
            allow_tools: Whether to include the registered tool specifications.

        Returns:
            The first choice's assistant message.

        """
        response = self.client.chat.completions.create(
            model=self.llm_endpoint,
            messages=messages,
            tools=(self.tool_specs or omit) if allow_tools else omit,  # type: ignore
        )
        return response.choices[0].message

    @mlflow.trace(name="execute_tool", span_type=SpanType.TOOL)
    def _execute_tool(self, name: str, raw_arguments: str) -> str:
        """Parse JSON tool arguments and invoke the registered tool function.

        Args:
            name: Registered tool name.
            raw_arguments: JSON-encoded keyword arguments for the tool.

        Returns:
            Stringified result returned by the tool's execution function.

        """
        arguments = json.loads(raw_arguments)

        return str(self.tools[name].exec_fn(**arguments))

    def _append_message(
        self,
        messages: list[ChatCompletionMessageParam],
        message: ChatCompletionMessageParam,
        conversation_id: str,
    ) -> None:
        """Persist a new message before adding it to the conversation."""
        if self.memory is not None:
            self.memory.save_messages(conversation_id, [dict(message)])

        messages.append(message)

    @staticmethod
    def _find_history_overlap(
        previous: list[ChatCompletionMessageParam],
        incoming: list[ChatCompletionMessageParam],
    ) -> int:
        """Find repeated request history at the end of persisted messages.

        Args:
            previous: Messages already stored for the conversation.
            incoming: Messages supplied by the current MLflow request.

        Returns:
            Number of leading incoming messages already present at the stored
            history boundary.

        """
        max_overlap = min(len(previous), len(incoming))
        for overlap in range(max_overlap, 0, -1):
            if previous[-overlap:] == incoming[:overlap]:
                return overlap
        return 0


def _remove_conversation_ids(value: object) -> object:
    """Copy trace inputs while removing native conversation IDs.

    Args:
        value: Trace input value to sanitize.

    Returns:
        A copy with all ``conversation_id`` fields removed.

    """
    if isinstance(value, dict):
        return {key: _remove_conversation_ids(item) for key, item in value.items() if key != "conversation_id"}
    if isinstance(value, list):
        return [_remove_conversation_ids(item) for item in value]
    return value
