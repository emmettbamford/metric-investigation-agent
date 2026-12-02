"""Planted incidents and their ground truth.

The data generator (`mia.generate`) plants each incident below into the synthetic
warehouse. The same records are the answer key for the phase 3 eval, so the agent
must never be given this module: it only sees the neutral `prompt` text.
"""
from __future__ import annotations

from datetime import date

# Simulation window
START = date(2026, 5, 1)
END = date(2026, 10, 31)

# --- Planted incident parameters (read by the generator) -------------------
# S1: silent partial load. Half of macOS activity rows for one day never land,
#     but the pipeline still reports success.
OUTAGE_DATE = date(2026, 6, 17)
OUTAGE_PLATFORM = "macOS"
OUTAGE_DROP_SHARE = 0.5

# S2: a release breaks Agent Mode on Linux until the next release fixes it.
BUGGY_RELEASE = date(2026, 8, 12)
HOTFIX_RELEASE = date(2026, 8, 26)
BUGGY_PLATFORM = "Linux"
BUGGY_KEEP_SHARE = 0.25  # share of agent conversations that still succeed

# S3: a featured launch brings a wave of low-intent signups (pure mix shift).
LAUNCH_SIGNUPS = {date(2026, 9, 15): 1800, date(2026, 9, 16): 900, date(2026, 9, 17): 400}

# S4: free-plan AI credit allowance cut.
PRICING_CHANGE = date(2026, 10, 1)
FREE_PLAN_KEEP_SHARE = 0.6

# S5: US holidays dampen activity for everyone (expected, not an incident).
HOLIDAY_FACTORS = {
    date(2026, 5, 25): 0.55,  # Memorial Day
    date(2026, 6, 29): 0.85,
    date(2026, 6, 30): 0.85,
    date(2026, 7, 1): 0.83,
    date(2026, 7, 2): 0.80,
    date(2026, 7, 3): 0.50,   # Independence Day (observed)
    date(2026, 9, 7): 0.55,   # Labor Day
}

# --- Ground truth -----------------------------------------------------------
# verdict: data_issue | real_change | expected
SCENARIOS = [
    {
        "id": "S1_partial_load",
        "prompt": "Daily active users dropped sharply on 2026-06-17 compared with the "
                  "previous Wednesday. What happened?",
        "metric": "daily_active_users",
        "baseline": ("2026-06-10", "2026-06-10"),
        "comparison": ("2026-06-17", "2026-06-17"),
        "expected": {
            "verdict": "data_issue",
            "root_cause": "Partial load of fct_daily_activity: about half of macOS rows "
                          "for 2026-06-17 are missing even though the load reported success.",
            "dimension": "platform",
            "segment": "macOS",
        },
    },
    {
        "id": "S2_linux_agent_regression",
        "prompt": "Agent conversations per active user fell in the two weeks starting "
                  "2026-08-12. Why?",
        "metric": "agent_conversations_per_active_user",
        "baseline": ("2026-07-29", "2026-08-11"),
        "comparison": ("2026-08-12", "2026-08-25"),
        "expected": {
            "verdict": "real_change",
            "root_cause": "Release v0.2026.08.12 broke Agent Mode on Linux; usage "
                          "recovered as users upgraded to v0.2026.08.26.",
            "dimension": "platform",
            "segment": "Linux",
            "secondary": {"dimension": "app_version", "segment": "v0.2026.08.12"},
        },
    },
    {
        "id": "S3_launch_mix_shift",
        "prompt": "7-day activation rate for signups on 2026-09-15 to 2026-09-17 is far "
                  "below normal. Did onboarding break?",
        "metric": "activation_rate_7d",
        "baseline": ("2026-09-01", "2026-09-14"),
        "comparison": ("2026-09-15", "2026-09-17"),
        "expected": {
            "verdict": "real_change",
            "root_cause": "Mix shift: a featured launch brought a wave of low-intent "
                          "signups. Activation within each existing channel is unchanged.",
            "dimension": "acquisition_channel",
            "segment": "launch",
            "effect": "mix",
        },
    },
    {
        "id": "S4_free_plan_credit_cut",
        "prompt": "AI credits used dropped in the first two weeks of October. What "
                  "is driving it?",
        "metric": "ai_credits_used",
        "baseline": ("2026-09-17", "2026-09-30"),
        "comparison": ("2026-10-01", "2026-10-14"),
        "expected": {
            "verdict": "real_change",
            "root_cause": "Free-plan monthly AI credit allowance was cut on 2026-10-01, "
                          "reducing agent usage on the free plan only.",
            "dimension": "plan",
            "segment": "free",
        },
    },
    {
        "id": "S5_holiday_week",
        "prompt": "Daily active users were down during the week of 2026-06-29. "
                  "Should we be worried?",
        "metric": "daily_active_users",
        "baseline": ("2026-06-22", "2026-06-26"),
        "comparison": ("2026-06-29", "2026-07-03"),
        "expected": {
            "verdict": "expected",
            "root_cause": "US Independence Day holiday week. The dip is spread evenly "
                          "across segments, data health is clean, and other US holidays "
                          "show the same pattern.",
            "dimension": None,
            "segment": None,
        },
    },
]
