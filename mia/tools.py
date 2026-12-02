"""Investigation tools.

Every tool is a plain, deterministic Python method that returns JSON-friendly
dicts. In phase 2 the agent calls these; the model decides where to look, and
these functions do all of the arithmetic.
"""
from __future__ import annotations

import re
import threading
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from mia.generate import DB_PATH
from mia.metrics import METRICS, Metric, get_metric

SQL_TIMEOUT_SECONDS = 10
_FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|drop|create|alter|attach|detach|copy|export|import|install|"
    r"load|pragma|call|set|checkpoint|vacuum|read_\w+|glob)\b",
    re.IGNORECASE,
)


def _parse_date(value: str | date, name: str) -> date:
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an ISO date like 2026-08-12, got {value!r}")


def _clean(value: Any) -> Any:
    """Make values JSON-serializable and tidy for an LLM to read."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        value = value.to_pydatetime()
    if isinstance(value, datetime):
        return value.date().isoformat() if value.time() == datetime.min.time() else value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if hasattr(value, "item"):  # numpy scalar
        value = value.item()
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return round(value, 4)
    return value


class InvestigationTools:
    def __init__(self, db_path: Path | str = DB_PATH):
        self.con = duckdb.connect(str(db_path), read_only=True,
                                  config={"enable_external_access": False})
        self.data_start, self.data_end = self.con.execute(
            "SELECT MIN(activity_date), MAX(activity_date) FROM fct_daily_activity").fetchone()

    # ------------------------------------------------------------------ helpers
    def _daily_by_segment(self, metric: Metric, start: date, end: date,
                          dimension: str | None = None,
                          filters: dict[str, str] | None = None) -> pd.DataFrame:
        filters = filters or {}
        for key in ([dimension] if dimension else []) + list(filters):
            if key not in metric.dimensions:
                raise ValueError(f"'{key}' is not a dimension of {metric.name}. "
                                 f"Allowed: {metric.dimensions}")
        where = [f"{metric.date_column} BETWEEN ? AND ?"]
        if metric.filter:
            where.append(metric.filter)
        where += [f"{key} = ?" for key in filters]
        segment = dimension or "'all'"
        denominator = metric.denominator or "NULL"
        sql = f"""
            SELECT CAST({metric.date_column} AS DATE) AS day, {segment} AS segment,
                   {metric.numerator} AS numerator, {denominator} AS denominator
            FROM {metric.source}
            WHERE {' AND '.join(where)}
            GROUP BY 1, 2
        """
        return self.con.execute(sql, [start, end, *filters.values()]).df()

    # -------------------------------------------------------------------- tools
    def list_metrics(self) -> dict:
        """Names and descriptions of every governed metric."""
        return {"metrics": [{"name": m.name, "kind": m.kind, "description": m.description}
                            for m in METRICS.values()]}

    def get_metric_definition(self, metric: str) -> dict:
        """The full definition of one metric, including its SQL and dimensions."""
        return _clean(get_metric(metric).to_dict())

    def get_schema(self) -> dict:
        """Tables and views with their columns, for writing ad hoc SQL."""
        rows = self.con.execute("""
            SELECT table_name, column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = 'main'
            ORDER BY table_name, ordinal_position
        """).fetchall()
        schema: dict[str, list[str]] = {}
        for table, column, dtype in rows:
            schema.setdefault(table, []).append(f"{column} {dtype}")
        return {"tables": schema, "data_end_date": _clean(self.data_end)}

    def get_metric_series(self, metric: str, start_date: str, end_date: str,
                          filters: dict[str, str] | None = None) -> dict:
        """Daily values of a metric, optionally filtered to one segment per dimension."""
        m = get_metric(metric)
        start, end = _parse_date(start_date, "start_date"), _parse_date(end_date, "end_date")
        df = self._daily_by_segment(m, start, end, filters=filters)
        all_days = pd.DataFrame({"day": pd.date_range(start, end).date})
        df = all_days.merge(df.drop(columns="segment").assign(day=lambda x: pd.to_datetime(x["day"]).dt.date),
                            on="day", how="left")
        in_range = (df["day"] >= self.data_start) & (df["day"] <= self.data_end)
        df.loc[in_range, "numerator"] = df.loc[in_range, "numerator"].fillna(0)
        if m.kind == "ratio":
            df["value"] = df["numerator"] / df["denominator"]
        else:
            df["value"] = df["numerator"]
        notes = []
        if not in_range.all():
            notes.append(f"Data covers {self.data_start} to {self.data_end}; "
                         "days outside that range have no value.")
        if m.name == "activation_rate_7d" and end > self.data_end - timedelta(days=6):
            notes.append("Cohorts from the last 7 days of data are not yet complete.")
        return _clean({
            "metric": metric, "filters": filters or {},
            "series": df[["day", "value", "numerator", "denominator"]].to_dict("records"),
            "notes": notes,
        })

    def find_anomalies(self, metric: str, start_date: str, end_date: str,
                       threshold_pct: float = 0.20) -> dict:
        """Days whose value differs from the median of the previous 4 same weekdays
        by at least threshold_pct. Simple by design: it does not adjust for growth
        trends, so treat flags as leads to check, not conclusions."""
        start, end = _parse_date(start_date, "start_date"), _parse_date(end_date, "end_date")
        series = self.get_metric_series(metric, (start - timedelta(days=28)).isoformat(),
                                        end.isoformat())["series"]
        df = pd.DataFrame(series)
        df["day"] = pd.to_datetime(df["day"])
        def expected(d: pd.Timestamp) -> float:
            prior = df.loc[df["day"].isin([d - pd.Timedelta(weeks=k) for k in range(1, 5)]), "value"]
            prior = prior.dropna()
            return prior.median() if len(prior) == 4 else float("nan")

        df["expected"] = [expected(d) for d in df["day"]]
        df["pct_deviation"] = df["value"] / df["expected"] - 1
        in_window = df["day"] >= pd.Timestamp(start)
        skipped = int((in_window & df["expected"].isna()).sum())
        df = df[in_window & (df["pct_deviation"].abs() >= threshold_pct)]
        return _clean({
            "metric": metric, "threshold_pct": threshold_pct,
            "method": "value vs. median of the previous 4 same weekdays",
            "days_skipped_without_4_weeks_of_history": skipped,
            "anomalies": [{"day": r.day.date(), "value": r.value, "expected": r.expected,
                           "pct_deviation": r.pct_deviation} for r in df.itertuples()],
        })

    def check_data_health(self, start_date: str, end_date: str,
                          table: str = "fct_daily_activity") -> dict:
        """Freshness, completeness, volume and duplicate checks for a table's daily loads."""
        start, end = _parse_date(start_date, "start_date"), _parse_date(end_date, "end_date")
        runs = self.con.execute("""
            SELECT partition_date, loaded_at, status, source_row_count, loaded_row_count,
                   loaded_row_count / NULLIF(source_row_count, 0) AS completeness,
                   date_diff('minute', partition_date + INTERVAL 1 DAY, loaded_at) / 60.0
                       AS hours_after_day_end,
                   loaded_row_count / NULLIF(MEDIAN(loaded_row_count) OVER (
                       PARTITION BY dayofweek(partition_date) ORDER BY partition_date
                       ROWS BETWEEN 4 PRECEDING AND 1 PRECEDING), 0) - 1
                       AS volume_vs_same_weekday
            FROM pipeline_runs
            WHERE table_name = ?
            ORDER BY partition_date
        """, [table]).df()
        if runs.empty:
            raise ValueError(f"No pipeline runs recorded for table '{table}'")
        runs["partition_date"] = pd.to_datetime(runs["partition_date"]).dt.date
        runs = runs[(runs["partition_date"] >= start) & (runs["partition_date"] <= end)]

        issues = []
        for r in runs.itertuples():
            if r.status != "success":
                issues.append({"day": r.partition_date, "check": "status", "detail": r.status})
            if r.completeness is not None and r.completeness < 0.99:
                issues.append({"day": r.partition_date, "check": "completeness",
                               "detail": f"loaded {r.loaded_row_count:,} of {r.source_row_count:,} "
                                         f"source rows ({r.completeness:.1%})"})
            if r.hours_after_day_end > 6:
                issues.append({"day": r.partition_date, "check": "freshness",
                               "detail": f"loaded {r.hours_after_day_end:.1f} hours after the day ended"})
            if pd.notna(r.volume_vs_same_weekday) and abs(r.volume_vs_same_weekday) > 0.30:
                issues.append({"day": r.partition_date, "check": "volume",
                               "detail": f"{r.volume_vs_same_weekday:+.0%} rows vs. recent same weekdays"})
        dupes = self.con.execute("""
            SELECT COUNT(*) - COUNT(DISTINCT (user_id, activity_date))
            FROM fct_daily_activity WHERE activity_date BETWEEN ? AND ?
        """, [start, end]).fetchone()[0] if table == "fct_daily_activity" else 0
        if dupes:
            issues.append({"day": None, "check": "duplicates", "detail": f"{dupes:,} duplicate rows"})
        return _clean({
            "table": table, "days_checked": len(runs),
            "status": "issues_found" if issues else "healthy",
            "issues": issues,
            "note": "Volume can also move with real behavior (holidays, launches); "
                    "completeness compares loaded rows with the source system.",
        })

    def get_change_log(self, start_date: str, end_date: str,
                       change_types: list[str] | None = None) -> dict:
        """Releases, experiments, pricing, marketing and calendar events in a date range."""
        start, end = _parse_date(start_date, "start_date"), _parse_date(end_date, "end_date")
        df = self.con.execute("""
            SELECT * FROM change_log WHERE change_date BETWEEN ? AND ? ORDER BY change_date
        """, [start, end]).df()
        if change_types:
            df = df[df["change_type"].isin(change_types)]
        return _clean({"changes": df.to_dict("records")})

    def decompose_change(self, metric: str, dimension: str,
                         baseline_start: str, baseline_end: str,
                         comparison_start: str, comparison_end: str,
                         filters: dict[str, str] | None = None,
                         top_n: int = 10) -> dict:
        """Attribute a metric's change between two periods to the segments of one dimension.

        count metrics: each segment's change in average daily value, its share of the
            total change, and lift (share of change / share of baseline). Lift near 1
            for every segment means the change is broad-based.
        ratio metrics: each segment's contribution split into a rate effect (the
            segment's own value moved) and a mix effect (the segment's weight moved).
            Contributions sum exactly to the overall change.
        filters: optional {dimension: value} to decompose within one slice,
            e.g. {"platform": "Linux"} with dimension "app_version".
        """
        m = get_metric(metric)
        periods = {
            "baseline": (_parse_date(baseline_start, "baseline_start"),
                         _parse_date(baseline_end, "baseline_end")),
            "comparison": (_parse_date(comparison_start, "comparison_start"),
                           _parse_date(comparison_end, "comparison_end")),
        }
        agg = {}
        for label, (start, end) in periods.items():
            df = self._daily_by_segment(m, start, end, dimension=dimension, filters=filters)
            agg[label] = df.groupby("segment")[["numerator", "denominator"]].sum(min_count=1)
        seg = agg["baseline"].join(agg["comparison"], how="outer", lsuffix="_a", rsuffix="_b")
        seg[["numerator_a", "numerator_b"]] = seg[["numerator_a", "numerator_b"]].fillna(0)
        days_a, days_b = [(end - start).days + 1 for start, end in periods.values()]

        if m.kind == "count":
            seg["baseline_value"] = seg["numerator_a"] / days_a
            seg["comparison_value"] = seg["numerator_b"] / days_b
            total_a, total_b = seg["baseline_value"].sum(), seg["comparison_value"].sum()
            delta = total_b - total_a
            seg["contribution"] = seg["comparison_value"] - seg["baseline_value"]
            seg["share_of_change"] = seg["contribution"] / delta if delta else 0.0
            seg["baseline_weight"] = seg["baseline_value"] / total_a
            seg["lift"] = seg["share_of_change"] / seg["baseline_weight"]
            cols = ["baseline_value", "comparison_value", "contribution",
                    "share_of_change", "baseline_weight", "lift"]
            effects = None
        else:
            seg[["denominator_a", "denominator_b"]] = seg[["denominator_a", "denominator_b"]].fillna(0)
            den_a, den_b = seg["denominator_a"].sum(), seg["denominator_b"].sum()
            total_a = seg["numerator_a"].sum() / den_a
            total_b = seg["numerator_b"].sum() / den_b
            delta = total_b - total_a
            w_a, w_b = seg["denominator_a"] / den_a, seg["denominator_b"] / den_b
            r_a = (seg["numerator_a"] / seg["denominator_a"]).where(seg["denominator_a"] > 0)
            r_b = (seg["numerator_b"] / seg["denominator_b"]).where(seg["denominator_b"] > 0)
            r_a, r_b = r_a.fillna(r_b), r_b.fillna(r_a)  # a segment missing from one period is pure mix
            r_bar, w_bar = (r_a + r_b) / 2, (w_a + w_b) / 2
            seg["baseline_value"], seg["comparison_value"] = r_a, r_b
            seg["baseline_weight"], seg["comparison_weight"] = w_a, w_b
            seg["rate_effect"] = w_bar * (r_b - r_a)
            seg["mix_effect"] = (w_b - w_a) * (r_bar - (total_a + total_b) / 2)
            seg["contribution"] = seg["rate_effect"] + seg["mix_effect"]
            seg["share_of_change"] = seg["contribution"] / delta if delta else 0.0
            cols = ["baseline_value", "comparison_value", "baseline_weight", "comparison_weight",
                    "rate_effect", "mix_effect", "contribution", "share_of_change"]
            effects = {"rate_effect_total": seg["rate_effect"].sum(),
                       "mix_effect_total": seg["mix_effect"].sum()}

        seg = seg.reindex(seg["contribution"].abs().sort_values(ascending=False).index)
        segments = [{"segment": idx, **{c: row[c] for c in cols}}
                    for idx, row in seg.head(top_n).iterrows()]
        result = {
            "metric": metric, "kind": m.kind, "dimension": dimension, "filters": filters or {},
            "baseline": [p.isoformat() for p in periods["baseline"]],
            "comparison": [p.isoformat() for p in periods["comparison"]],
            "overall": {"baseline_value": total_a, "comparison_value": total_b,
                        "abs_change": delta, "pct_change": delta / total_a if total_a else None},
            "segments": segments,
            "segments_total": len(seg),
        }
        if effects:
            result["effects"] = effects
        new = [s for s in seg.index if seg.loc[s, "numerator_a"] == 0 and seg.loc[s, "numerator_b"] != 0
               and (m.kind == "count" or seg.loc[s, "denominator_a"] == 0)]
        gone = [s for s in seg.index if m.kind == "ratio" and seg.loc[s, "denominator_b"] == 0]
        notes = []
        if new:
            notes.append(f"Segments only in the comparison period: {new}. Their effect appears "
                         "as mix; compare their value with other segments to judge their rate.")
        if gone:
            notes.append(f"Segments only in the baseline period: {gone}.")
        result["notes"] = notes
        return _clean(result)

    def run_readonly_sql(self, query: str, max_rows: int = 100) -> dict:
        """Run one read-only SELECT against the warehouse (row limit and timeout applied)."""
        q = query.strip().rstrip(";").strip()
        if ";" in q:
            raise ValueError("Only one SQL statement is allowed.")
        if not re.match(r"^(select|with)\b", q, re.IGNORECASE):
            raise ValueError("Only SELECT (or WITH ... SELECT) queries are allowed.")
        if _FORBIDDEN_SQL.search(q):
            raise ValueError("Query uses a statement or function that is not allowed.")
        max_rows = max(1, min(int(max_rows), 1000))
        timer = threading.Timer(SQL_TIMEOUT_SECONDS, self.con.interrupt)
        timer.start()
        try:
            df = self.con.execute(f"SELECT * FROM ({q}) AS _q LIMIT {max_rows + 1}").df()
        finally:
            timer.cancel()
        return _clean({
            "columns": list(df.columns),
            "rows": df.head(max_rows).to_dict("records"),
            "truncated": len(df) > max_rows,
        })

    def close(self) -> None:
        self.con.close()
