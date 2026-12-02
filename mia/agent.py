"""The metric investigation agent (phase 2).

Claude decides which tool to call next; the tools in `mia.tools` do every calculation.
The loop runs locally with the Anthropic SDK's tool runner, so the warehouse never
leaves this machine. The final answer is a validated `InvestigationReport`.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import anthropic
from anthropic import beta_tool
from pydantic import BaseModel, Field

from mia.tools import InvestigationTools

MODEL = "claude-opus-5-5"
EFFORT = "high"            # investigations are multi-step tool work; Opus 5.5 defaults to medium
MAX_TOKENS = 16000         # per reply; the runner is non-streaming
MAX_ITERATIONS = 25        # hard cap on model replies per investigation
TOOL_OUTPUT_CHAR_LIMIT = 20000
PRICE_PER_MTOK = {"input": 4.00, "output": 20.00, "cache_read": 0.20, "cache_write": 5.00}


# --------------------------------------------------------------------------- report
class Evidence(BaseModel):
    claim: str = Field(description="One finding, stated plainly, with the number that supports it.")
    tool: str = Field(description="The tool whose output contains that number.")


class InvestigationReport(BaseModel):
    verdict: Literal["data_issue", "real_change", "expected", "inconclusive"]
    headline: str = Field(description="One sentence a stakeholder can act on.")
    root_cause: str
    affected_dimension: Optional[str] = Field(
        description="Dimension that localizes the change (e.g. platform), or null if broad-based.")
    affected_segment: Optional[str] = Field(
        description="Segment of that dimension (e.g. Linux), or null if broad-based.")
    effect_type: Literal["rate", "mix", "both", "volume", "not_applicable"] = Field(
        description="rate: a segment's own value moved; mix: segment weights moved; "
                    "volume: a count metric moved; not_applicable: e.g. a data issue.")
    share_of_change_explained: Optional[float] = Field(
        description="Share of the overall change the root cause accounts for (0 to 1), "
                    "copied from a tool result, or null if no tool measured it.")
    evidence: list[Evidence]
    ruled_out: list[str] = Field(description="Alternative explanations checked and rejected, and why.")
    confidence: Literal["low", "medium", "high"]
    next_steps: list[str]


SYSTEM_PROMPT = """\
You are a senior analytics engineer investigating why a product metric moved. The company \
makes a developer tool with an AI agent feature. You have read-only tools over its warehouse.

Decide which of these explains the movement:
- data_issue: the data does not reflect reality (missing, late, duplicated or broken data).
- real_change: user behavior or the user base really changed (a bug, a pricing change, a \
launch, a shift in the mix of users).
- expected: a normal seasonal or calendar pattern that needs no action.
- inconclusive: the evidence does not support any of these with reasonable confidence.

How to investigate:
- Confirm the movement and its size first, using the metric's governed definition.
- Check data health for the affected dates before trusting any number.
- Check the change log for releases, experiments, pricing, launches and holidays nearby.
- Use decompose_change across several dimensions to find where the change is concentrated. \
For ratio metrics, separate rate effects from mix effects. A change spread evenly across \
segments (lift near 1 everywhere) points to something broad, like a holiday.
- Stop once one explanation accounts for most of the change and you have checked the obvious \
alternatives. Prefer a few decisive checks over many redundant ones.

Rules:
- Every number in your report must come from a tool result. Do not estimate, extrapolate or \
recompute values the tools did not return.
- A change log entry near the date is a lead, not proof: confirm it in the data.
- If the evidence is mixed, say so and lower your confidence rather than forcing a verdict.

Your final reply is the JSON report. Data covers {data_start} to {data_end}.
"""


# ---------------------------------------------------------------------------- tools
@dataclass
class ToolCall:
    name: str
    input: dict
    output: Any
    is_error: bool
    seconds: float


def make_tools(wh: InvestigationTools, trace: list[ToolCall]) -> list:
    """Wrap each warehouse tool for Claude, recording every call in `trace`."""

    def call(name: str, fn, **kwargs) -> str:
        start = time.perf_counter()
        try:
            out = fn(**kwargs)
        except Exception as exc:  # recorded, then re-raised so the runner reports it to Claude
            trace.append(ToolCall(name, kwargs, str(exc), True, time.perf_counter() - start))
            raise
        trace.append(ToolCall(name, kwargs, out, False, time.perf_counter() - start))
        text = json.dumps(out)
        if len(text) > TOOL_OUTPUT_CHAR_LIMIT:
            text = text[:TOOL_OUTPUT_CHAR_LIMIT] + ' ... [truncated: narrow the date range or filters]'
        return text

    @beta_tool
    def list_metrics() -> str:
        """List every governed metric with its kind (count or ratio) and description."""
        return call("list_metrics", wh.list_metrics)

    @beta_tool
    def get_metric_definition(metric: str) -> str:
        """Get a metric's full definition: source, SQL, filter and the dimensions it can be split by.

        Args:
            metric: Metric name from list_metrics.
        """
        return call("get_metric_definition", wh.get_metric_definition, metric=metric)

    @beta_tool
    def get_schema() -> str:
        """List warehouse tables and views with their columns, for writing ad hoc SQL."""
        return call("get_schema", wh.get_schema)

    @beta_tool
    def get_metric_series(metric: str, start_date: str, end_date: str,
                          filters: Optional[dict[str, str]] = None) -> str:
        """Daily values of a metric, optionally restricted to one segment per dimension.

        Args:
            metric: Metric name.
            start_date: First day, YYYY-MM-DD.
            end_date: Last day, YYYY-MM-DD.
            filters: Optional {dimension: value}, e.g. {"platform": "Linux"}.
        """
        return call("get_metric_series", wh.get_metric_series, metric=metric,
                    start_date=start_date, end_date=end_date, filters=filters)

    @beta_tool
    def find_anomalies(metric: str, start_date: str, end_date: str,
                       threshold_pct: float = 0.20) -> str:
        """Days whose value differs from the median of the previous 4 same weekdays by at least
        threshold_pct. Does not adjust for growth, so flags are leads, not conclusions.

        Args:
            metric: Metric name.
            start_date: First day to check, YYYY-MM-DD.
            end_date: Last day to check, YYYY-MM-DD.
            threshold_pct: Minimum absolute deviation to flag, e.g. 0.2 for 20%.
        """
        return call("find_anomalies", wh.find_anomalies, metric=metric, start_date=start_date,
                    end_date=end_date, threshold_pct=threshold_pct)

    @beta_tool
    def check_data_health(start_date: str, end_date: str) -> str:
        """Check fct_daily_activity loads: completeness against the source system, freshness,
        volume against recent same weekdays, and duplicates.

        Args:
            start_date: First day, YYYY-MM-DD.
            end_date: Last day, YYYY-MM-DD.
        """
        return call("check_data_health", wh.check_data_health,
                    start_date=start_date, end_date=end_date)

    @beta_tool
    def get_change_log(start_date: str, end_date: str,
                       change_types: Optional[list[str]] = None) -> str:
        """Releases, experiments, pricing changes, marketing events and holidays in a date range.

        Args:
            start_date: First day, YYYY-MM-DD.
            end_date: Last day, YYYY-MM-DD.
            change_types: Optional subset of: release, experiment, pricing, marketing, calendar, other.
        """
        return call("get_change_log", wh.get_change_log, start_date=start_date,
                    end_date=end_date, change_types=change_types)

    @beta_tool
    def decompose_change(metric: str, dimension: str, baseline_start: str, baseline_end: str,
                         comparison_start: str, comparison_end: str,
                         filters: Optional[dict[str, str]] = None) -> str:
        """Attribute a metric's change between two periods to the segments of one dimension.

        Count metrics: each segment's change in average daily value, share of the total change,
        and lift (share of change / share of baseline; near 1 everywhere means broad-based).
        Ratio metrics: each segment's contribution split into rate effect (its own value moved)
        and mix effect (its weight moved); contributions sum to the overall change.

        Args:
            metric: Metric name.
            dimension: One of the metric's dimensions, e.g. platform, plan, acquisition_channel,
                app_version, company_size.
            baseline_start: Baseline period start, YYYY-MM-DD.
            baseline_end: Baseline period end, YYYY-MM-DD.
            comparison_start: Comparison period start, YYYY-MM-DD.
            comparison_end: Comparison period end, YYYY-MM-DD.
            filters: Optional {dimension: value} to decompose within one slice,
                e.g. {"platform": "Linux"} with dimension "app_version".
        """
        return call("decompose_change", wh.decompose_change, metric=metric, dimension=dimension,
                    baseline_start=baseline_start, baseline_end=baseline_end,
                    comparison_start=comparison_start, comparison_end=comparison_end,
                    filters=filters)

    @beta_tool
    def run_readonly_sql(query: str, max_rows: int = 100) -> str:
        """Run one read-only SELECT against the DuckDB warehouse. Use only when the other tools
        cannot answer the question. Row limit and timeout apply; file access is blocked.

        Args:
            query: A single SELECT or WITH ... SELECT statement (DuckDB SQL).
            max_rows: Maximum rows to return (1 to 1000).
        """
        return call("run_readonly_sql", wh.run_readonly_sql, query=query, max_rows=max_rows)

    return [list_metrics, get_metric_definition, get_schema, get_metric_series, find_anomalies,
            check_data_health, get_change_log, decompose_change, run_readonly_sql]


# -------------------------------------------------------------------------- display
def report_markdown(report: InvestigationReport) -> str:
    seg = (f"{report.affected_dimension} = {report.affected_segment}"
           if report.affected_segment else "broad-based (no single segment)")
    share = (f"{report.share_of_change_explained:.0%}"
             if report.share_of_change_explained is not None else "not measured")
    lines = [
        f"### {report.verdict.replace('_', ' ').title()} ({report.confidence} confidence)",
        f"**{report.headline}**", "",
        f"**Root cause:** {report.root_cause}", "",
        f"**Where:** {seg} | **Effect:** {report.effect_type} | **Share of change explained:** {share}", "",
        "**Evidence**", *[f"- {e.claim} *({e.tool})*" for e in report.evidence], "",
        "**Ruled out**", *[f"- {r}" for r in report.ruled_out or ["(none listed)"]], "",
        "**Next steps**", *[f"- {s}" for s in report.next_steps or ["(none listed)"]],
    ]
    return "\n".join(lines)


def trace_rows(trace: list[ToolCall]) -> list[dict]:
    return [{"step": i + 1, "tool": c.name,
             "input": json.dumps({k: v for k, v in c.input.items() if v is not None}),
             "error": c.output if c.is_error else "", "seconds": round(c.seconds, 2)}
            for i, c in enumerate(trace)]


# ---------------------------------------------------------------------------- agent
@dataclass
class InvestigationResult:
    question: str
    report: Optional[InvestigationReport]
    trace: list[ToolCall]
    stop_reason: Optional[str]
    model_replies: int
    usage: dict = field(default_factory=dict)
    seconds: float = 0.0
    error: Optional[str] = None

    @property
    def cost_usd(self) -> float:
        u = self.usage
        return (u.get("input_tokens", 0) * PRICE_PER_MTOK["input"]
                + u.get("output_tokens", 0) * PRICE_PER_MTOK["output"]
                + u.get("cache_read_input_tokens", 0) * PRICE_PER_MTOK["cache_read"]
                + u.get("cache_creation_input_tokens", 0) * PRICE_PER_MTOK["cache_write"]) / 1e6


def investigate(question: str, wh: InvestigationTools,
                client: Optional[anthropic.Anthropic] = None,
                on_message=None) -> InvestigationResult:
    """Run one investigation. `on_message(message)` is called for each model reply."""
    client = client or anthropic.Anthropic()
    trace: list[ToolCall] = []
    usage: dict[str, int] = {}
    started = time.perf_counter()
    system = SYSTEM_PROMPT.format(data_start=wh.data_start, data_end=wh.data_end)

    runner = client.beta.messages.tool_runner(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        max_iterations=MAX_ITERATIONS,
        system=system,
        tools=make_tools(wh, trace),
        messages=[{"role": "user", "content": question}],
        output_config={"effort": EFFORT},
        output_format=InvestigationReport,
        cache_control={"type": "ephemeral"},
        # On a safety decline, re-run the turn on the server's chosen fallback model.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )

    replies, last = 0, None
    try:
        for message in runner:
            replies += 1
            last = message
            for key in ("input_tokens", "output_tokens",
                        "cache_read_input_tokens", "cache_creation_input_tokens"):
                usage[key] = usage.get(key, 0) + (getattr(message.usage, key, 0) or 0)
            if on_message:
                on_message(message)
    except anthropic.APIError as exc:
        return InvestigationResult(question, None, trace, None, replies, usage,
                                   time.perf_counter() - started, error=f"{type(exc).__name__}: {exc}")

    report, error = None, None
    stop_reason = getattr(last, "stop_reason", None)
    if stop_reason == "refusal":
        error = f"Model declined: {getattr(last, 'stop_details', None)}"
    elif stop_reason == "max_tokens":
        error = "Reply hit max_tokens before the report was complete."
    elif stop_reason == "tool_use":
        error = f"Stopped after {MAX_ITERATIONS} replies without a final report."
    else:
        report = getattr(last, "parsed_output", None)
        if report is None:
            text = "".join(b.text for b in last.content if b.type == "text")
            try:
                report = InvestigationReport.model_validate_json(text)
            except ValueError as exc:
                error = f"Final reply was not a valid report: {exc}"
    return InvestigationResult(question, report, trace, stop_reason, replies, usage,
                               time.perf_counter() - started, error)
