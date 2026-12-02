"""Metric registry: the governed definitions every tool computes from.

In production this would be generated from dbt/Dataform models and their metadata.
Two kinds of metric:
  - "count": additive per day (e.g. DAU). A period's value is the average per day.
  - "ratio": numerator / denominator, both additive. A period's value is
    sum(numerator) / sum(denominator), which lets us split a change into
    mix effects (segment weights moved) and rate effects (segment values moved).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

ACTIVITY_DIMENSIONS = ["platform", "plan", "acquisition_channel", "app_version", "company_size"]
USER_DIMENSIONS = ["platform", "plan", "acquisition_channel", "company_size"]


@dataclass(frozen=True)
class Metric:
    name: str
    description: str
    kind: str                # "count" or "ratio"
    source: str              # table or view
    date_column: str
    numerator: str           # SQL aggregate
    denominator: str | None = None
    filter: str | None = None
    dimensions: list[str] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


METRICS: dict[str, Metric] = {m.name: m for m in [
    Metric(
        name="daily_active_users",
        description="Distinct users with at least one session that day.",
        kind="count", source="activity_enriched", date_column="activity_date",
        numerator="COUNT(DISTINCT user_id)", filter="sessions > 0",
        dimensions=ACTIVITY_DIMENSIONS,
    ),
    Metric(
        name="agent_active_users",
        description="Distinct users with at least one Agent Mode conversation that day.",
        kind="count", source="activity_enriched", date_column="activity_date",
        numerator="COUNT(DISTINCT user_id)", filter="agent_conversations > 0",
        dimensions=ACTIVITY_DIMENSIONS,
    ),
    Metric(
        name="agent_conversations_per_active_user",
        description="Agent Mode conversations divided by active user-days.",
        kind="ratio", source="activity_enriched", date_column="activity_date",
        numerator="SUM(agent_conversations)", denominator="COUNT(*)", filter="sessions > 0",
        dimensions=ACTIVITY_DIMENSIONS,
    ),
    Metric(
        name="ai_credits_used",
        description="Total AI credits consumed per day.",
        kind="count", source="activity_enriched", date_column="activity_date",
        numerator="SUM(ai_credits_used)",
        dimensions=ACTIVITY_DIMENSIONS,
    ),
    Metric(
        name="activation_rate_7d",
        description="Share of new signups with an Agent Mode conversation within 7 days "
                    "of signup, by signup-date cohort.",
        kind="ratio", source="user_activation", date_column="signup_date",
        numerator="SUM(activated_7d)", denominator="COUNT(*)",
        dimensions=USER_DIMENSIONS,
        notes="Cohorts are complete only once 7 days have passed since signup.",
    ),
]}


def get_metric(name: str) -> Metric:
    if name not in METRICS:
        raise ValueError(f"Unknown metric '{name}'. Known metrics: {sorted(METRICS)}")
    return METRICS[name]
