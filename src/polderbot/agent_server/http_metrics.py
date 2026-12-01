"""Export request metrics without changing MLflow's trace provider."""

import os
import time

from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.metrics import Histogram
from opentelemetry.sdk.metrics import Histogram as SdkHistogram
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import (
    AggregationTemporality,
    PeriodicExportingMetricReader,
)
from starlette.applications import Starlette
from starlette.types import ASGIApp, Message, Receive, Scope, Send


def configure_http_metrics(app: Starlette) -> MeterProvider | None:
    """Record HTTP request counts and duration when App telemetry is configured.

    Args:
        app: Starlette application that should expose request middleware.

    Returns:
        The configured metrics provider, or ``None`` when no OTLP endpoint is set.

    """
    if not os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return None

    exporter = OTLPMetricExporter(preferred_temporality={SdkHistogram: AggregationTemporality.DELTA})
    reader = PeriodicExportingMetricReader(exporter, export_interval_millis=30000)
    provider = MeterProvider(metric_readers=[reader])
    duration = provider.get_meter("polderbot.http").create_histogram(
        "app.http.request.duration", unit="s", description="HTTP request duration"
    )
    app.add_middleware(HttpMetricsMiddleware, duration=duration)
    return provider


class HttpMetricsMiddleware:
    """Measure completed HTTP responses, including errors, without recording payloads."""

    def __init__(self, app: ASGIApp, duration: Histogram) -> None:
        """Initialize the middleware.

        Args:
            app: Next ASGI application in the middleware stack.
            duration: Histogram used to record request durations.

        """
        self.app = app
        self.duration = duration

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Forward a request and record its duration after the response completes.

        Args:
            scope: ASGI connection scope.
            receive: Callable used to receive ASGI messages.
            send: Callable used to send ASGI messages.

        """
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        start = time.perf_counter()
        status = 500

        async def send_response(message: Message) -> None:
            """Capture the response status before forwarding an ASGI message.

            Args:
                message: Outbound ASGI response message.

            """
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_response)
        finally:
            route = scope.get("route")
            self.duration.record(
                time.perf_counter() - start,
                {
                    "http.route": getattr(route, "path", "<unmatched>"),
                    "http.request.method": scope.get("method", "UNKNOWN"),
                    "http.response.status_code": status,
                },
            )
