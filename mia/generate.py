"""Generate a synthetic Warp-like product warehouse with planted metric incidents.

Run directly (`python -m mia.generate`) or call `build_warehouse()` from a notebook.
Everything is seeded, so the same data comes out every time.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from mia import scenarios as sc

SEED = 42
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_PATH = DATA_DIR / "warehouse.duckdb"

# channel: (share of normal signups, share who become agent users,
#           Beta(a, b) for daily engagement, mean lifetime in days)
CHANNELS = {
    "organic":  (0.50, 0.55, (3, 5), 150),
    "referral": (0.20, 0.65, (4, 5), 180),
    "paid":     (0.20, 0.40, (2, 6), 90),
    "content":  (0.10, 0.50, (3, 6), 120),
    "launch":   (0.00, 0.18, (1, 8), 20),
}
PLATFORMS = ["macOS", "Linux", "Windows"]
PLATFORM_P = [0.62, 0.23, 0.15]
SIZE_BANDS = ["1-10", "11-50", "51-200", "201-1000", "1000+"]
SIZE_P = [0.30, 0.30, 0.20, 0.12, 0.08]
INDUSTRIES = ["SaaS", "Fintech", "E-commerce", "Healthcare", "Media",
              "Developer Tools", "Gaming", "Consulting"]
WEEKDAY_FACTOR = np.array([1.0, 1.0, 1.0, 1.0, 0.95, 0.45, 0.40])  # Mon..Sun
PRE_PERIOD_USERS = 6000
FIRST_RELEASE = date(2026, 5, 6)
PRE_PERIOD_VERSION = "v0.2026.04.22"


def _version_name(d: date) -> str:
    return f"v0.{d:%Y.%m.%d}"


def _days() -> list[date]:
    n = (sc.END - sc.START).days + 1
    return [sc.START + timedelta(days=i) for i in range(n)]


def make_companies(rng: np.random.Generator, n: int = 600) -> pd.DataFrame:
    syllables = ["ar", "bel", "cor", "dax", "el", "fin", "gra", "hal", "io", "jun",
                 "kel", "lum", "mor", "nex", "or", "pix", "quo", "ra", "sol", "tek",
                 "ul", "vex", "wy", "zen"]
    names: set[str] = set()
    while len(names) < n:
        names.add("".join(rng.choice(syllables, size=int(rng.integers(2, 4)))))
    tlds = rng.choice([".com", ".io", ".dev", ".ai"], size=n, p=[0.5, 0.25, 0.15, 0.10])
    return pd.DataFrame({
        "company_id": np.arange(1, n + 1),
        "domain": [f"{name}{tld}" for name, tld in zip(sorted(names), tlds)],
        "size_band": rng.choice(SIZE_BANDS, size=n, p=SIZE_P),
        "industry": rng.choice(INDUSTRIES, size=n),
    })


def make_users(rng: np.random.Generator, companies: pd.DataFrame) -> pd.DataFrame:
    days = _days()
    signup_dates: list[date] = []
    channels: list[str] = []
    normal = [c for c in CHANNELS if CHANNELS[c][0] > 0]
    normal_p = [CHANNELS[c][0] for c in normal]

    # Users who signed up in the 180 days before the window starts
    for _ in range(PRE_PERIOD_USERS):
        signup_dates.append(sc.START - timedelta(days=int(rng.integers(1, 181))))
    channels += list(rng.choice(normal, size=PRE_PERIOD_USERS, p=normal_p))

    for t, d in enumerate(days):
        lam = 55 * (1 + 0.004 * t) * (0.6 if d.weekday() >= 5 else 1.0)
        lam *= sc.HOLIDAY_FACTORS.get(d, 1.0) ** 0.5
        n = int(rng.poisson(lam))
        signup_dates += [d] * n
        channels += list(rng.choice(normal, size=n, p=normal_p))
        extra = sc.LAUNCH_SIGNUPS.get(d, 0)
        signup_dates += [d] * extra
        channels += ["launch"] * extra

    n = len(signup_dates)
    channels_arr = np.array(channels)
    is_launch = channels_arr == "launch"

    # About 60% of users sign up with a work email; bigger companies get more users
    size_weight = companies["size_band"].map(dict(zip(SIZE_BANDS, [1, 2, 4, 8, 16]))).to_numpy()
    size_weight = size_weight / size_weight.sum()
    has_company = rng.random(n) < np.where(is_launch, 0.35, 0.60)
    company_idx = rng.choice(len(companies), size=n, p=size_weight)
    company_id = np.where(has_company, companies["company_id"].to_numpy()[company_idx], -1)
    size_band = np.where(has_company, companies["size_band"].to_numpy()[company_idx], "")
    domain = np.where(has_company, companies["domain"].to_numpy()[company_idx], "gmail.com")

    large = np.isin(size_band, ["201-1000", "1000+"])
    r = rng.random(n)
    plan = np.where(large & (r < 0.35) & ~is_launch, "enterprise",
                    np.where(r > np.where(is_launch, 0.97, 0.88), "pro", "free"))

    users = pd.DataFrame({
        "user_id": np.arange(1, n + 1),
        "signup_date": signup_dates,
        "platform": rng.choice(PLATFORMS, size=n, p=PLATFORM_P),
        "plan": plan,
        "acquisition_channel": channels_arr,
        "company_id": pd.array(np.where(company_id > 0, company_id, 0), dtype="Int64"),
        "email_domain": domain,
    })
    users.loc[users["company_id"] == 0, "company_id"] = pd.NA
    return users


def simulate_activity(rng: np.random.Generator,
                      users: pd.DataFrame) -> tuple[pd.DataFrame, list[date]]:
    days = _days()
    n = len(users)
    signup_idx = np.array([(d - sc.START).days for d in users["signup_date"]])
    ch = users["acquisition_channel"].to_numpy()
    plan = users["plan"].to_numpy()
    platform = users["platform"].to_numpy()

    a = np.array([CHANNELS[c][2][0] for c in ch], dtype=float)
    b = np.array([CHANNELS[c][2][1] for c in ch], dtype=float)
    p_daily = np.clip(rng.beta(a, b) * np.where(plan == "free", 1.0, 1.3), 0, 0.95)
    agent_user = rng.random(n) < np.array([CHANNELS[c][1] for c in ch])
    agent_lambda = rng.gamma(2.0, 1.5, size=n)
    lifetime = rng.exponential(np.array([CHANNELS[c][3] for c in ch], dtype=float))
    churn_idx = signup_idx + lifetime
    upgrade_lag = rng.geometric(0.35, size=n) - 1  # days before a user picks up a release

    releases = []
    d = FIRST_RELEASE
    while d <= sc.END:
        releases.append(d)
        d += timedelta(days=14)
    release_idx = np.array([(r - sc.START).days for r in releases])
    versions = np.array([PRE_PERIOD_VERSION] + [_version_name(r) for r in releases])
    buggy_k = releases.index(sc.BUGGY_RELEASE) + 1  # +1 because index 0 is pre-period

    frames = []
    for t, day in enumerate(days):
        idx = np.nonzero(signup_idx <= t)[0]
        p = p_daily[idx] * WEEKDAY_FACTOR[day.weekday()] * sc.HOLIDAY_FACTORS.get(day, 1.0)
        p = np.where(t > churn_idx[idx], p * 0.05, p)
        first_day = signup_idx[idx] == t
        p = np.where(first_day, 0.9, p)
        active = rng.random(len(idx)) < p
        u = idx[active]
        first_day = first_day[active]
        m = len(u)

        sessions = 1 + rng.poisson(2, m)
        commands = rng.poisson(sessions * 15)
        conv = np.where(agent_user[u], rng.poisson(agent_lambda[u]), rng.poisson(0.05, m))
        nudge = first_day & agent_user[u] & (conv == 0) & (rng.random(m) < 0.6)
        conv = np.where(nudge, 1, conv)

        ver_k = np.searchsorted(release_idx, t - upgrade_lag[u], side="right")
        # S2: the buggy release breaks Agent Mode on Linux
        broken = (ver_k == buggy_k) & (platform[u] == sc.BUGGY_PLATFORM)
        conv = np.where(broken, rng.binomial(conv, sc.BUGGY_KEEP_SHARE), conv)
        # S4: free plan hits the smaller AI credit allowance
        if day >= sc.PRICING_CHANGE:
            capped = plan[u] == "free"
            conv = np.where(capped, rng.binomial(conv, sc.FREE_PLAN_KEEP_SHARE), conv)
        credits = np.rint(conv * rng.gamma(4.0, 2.0, m)).astype(int)

        frames.append(pd.DataFrame({
            "user_id": users["user_id"].to_numpy()[u],
            "activity_date": day,
            "app_version": versions[ver_k],
            "sessions": sessions,
            "commands_run": commands,
            "agent_conversations": conv,
            "ai_credits_used": credits,
        }))
    return pd.concat(frames, ignore_index=True), releases


def apply_partial_load(rng: np.random.Generator, activity: pd.DataFrame,
                       users: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """S1: drop part of one day's rows, and record what the pipeline saw."""
    source_counts = activity.groupby("activity_date").size()
    plat = activity["user_id"].map(users.set_index("user_id")["platform"])
    hit = (activity["activity_date"] == sc.OUTAGE_DATE) & (plat == sc.OUTAGE_PLATFORM)
    drop = hit & (rng.random(len(activity)) < sc.OUTAGE_DROP_SHARE)
    activity = activity.loc[~drop].reset_index(drop=True)
    loaded_counts = activity.groupby("activity_date").size()

    runs = []
    for d in _days():
        loaded_at = datetime.combine(d + timedelta(days=1), datetime.min.time()) \
            + timedelta(hours=2, minutes=int(rng.integers(0, 40)))
        if d == date(2026, 8, 3):  # an unrelated late (but complete) load, as noise
            loaded_at += timedelta(hours=7, minutes=20)
        runs.append({
            "table_name": "fct_daily_activity",
            "partition_date": d,
            "loaded_at": loaded_at,
            "status": "success",  # the S1 failure is silent
            "source_row_count": int(source_counts.get(d, 0)),
            "loaded_row_count": int(loaded_counts.get(d, 0)),
        })
    return activity, pd.DataFrame(runs)


def make_change_log(releases: list[date]) -> pd.DataFrame:
    notes = [
        "Performance improvements and bug fixes",
        "Block sharing improvements; theme updates",
        "Command palette polish; faster startup",
        "Agent Mode context improvements",
        "Settings sync fixes",
    ]
    rows = []
    for i, r in enumerate(releases):
        note = notes[i % len(notes)]
        if r == sc.BUGGY_RELEASE:
            note = "Agent Mode: new streaming response renderer; Linux GPU renderer upgrade"
        elif r == sc.HOTFIX_RELEASE:
            note = "Fix: Agent Mode responses failing to render on some Linux systems"
        rows.append((r, "release", f"Release {_version_name(r)}", note, "all platforms"))
    rows += [
        (date(2026, 5, 25), "calendar", "Memorial Day (US)", "US public holiday", "US users"),
        (date(2026, 6, 1), "experiment", "command_palette_redesign",
         "50/50 test of the redesigned command palette", "all users"),
        (date(2026, 6, 16), "other", "Docs site redesign", "New docs site launched", "docs visitors"),
        (date(2026, 7, 3), "calendar", "Independence Day (US, observed)",
         "US public holiday; July 4 falls on a Saturday", "US users"),
        (date(2026, 8, 10), "experiment", "onboarding_checklist_v2",
         "New onboarding checklist for 50% of new signups", "new signups"),
        (date(2026, 9, 7), "calendar", "Labor Day (US)", "US public holiday", "US users"),
        (date(2026, 9, 15), "marketing", "Featured launch",
         "Warp featured on a developer news site and social channels", "new signups"),
        (date(2026, 9, 21), "experiment", "agent_suggestions_in_input",
         "Inline agent suggestions for 20% of users", "all users"),
        (sc.PRICING_CHANGE, "pricing", "Free plan AI credit change",
         "Free plan monthly AI credits reduced from 150 to 75; Pro and Enterprise unchanged",
         "free plan"),
    ]
    df = pd.DataFrame(rows, columns=["change_date", "change_type", "title", "description", "affected"])
    return df.sort_values("change_date").reset_index(drop=True)


VIEWS_SQL = f"""
CREATE OR REPLACE VIEW activity_enriched AS
SELECT
    a.user_id, a.activity_date, a.app_version, a.sessions, a.commands_run,
    a.agent_conversations, a.ai_credits_used,
    u.signup_date, u.platform, u.plan, u.acquisition_channel,
    COALESCE(c.size_band, 'personal email') AS company_size
FROM fct_daily_activity a
JOIN dim_users u USING (user_id)
LEFT JOIN dim_companies c USING (company_id);

CREATE OR REPLACE VIEW user_activation AS
SELECT
    u.user_id, u.signup_date, u.platform, u.plan, u.acquisition_channel,
    COALESCE(c.size_band, 'personal email') AS company_size,
    COALESCE(MAX(CASE WHEN a.agent_conversations > 0 THEN 1 ELSE 0 END), 0) AS activated_7d
FROM dim_users u
LEFT JOIN dim_companies c USING (company_id)
LEFT JOIN fct_daily_activity a
    ON a.user_id = u.user_id
   AND a.activity_date BETWEEN u.signup_date AND u.signup_date + INTERVAL 6 DAY
WHERE u.signup_date >= DATE '{sc.START}'
GROUP BY ALL;
"""


def build_warehouse(db_path: Path = DB_PATH, seed: int = SEED, verbose: bool = True) -> Path:
    rng = np.random.default_rng(seed)
    companies = make_companies(rng)
    users = make_users(rng, companies)
    activity, releases = simulate_activity(rng, users)
    activity, runs = apply_partial_load(rng, activity, users)
    change_log = make_change_log(releases)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    con = duckdb.connect(str(db_path))
    for name, df in [("dim_companies", companies), ("dim_users", users),
                     ("fct_daily_activity", activity), ("pipeline_runs", runs),
                     ("change_log", change_log)]:
        con.register("_df", df)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM _df")
        con.unregister("_df")
    con.execute(VIEWS_SQL)
    if verbose:
        for name in ["dim_companies", "dim_users", "fct_daily_activity", "pipeline_runs", "change_log"]:
            print(f"{name:<20} {con.execute(f'SELECT COUNT(*) FROM {name}').fetchone()[0]:>10,} rows")
    con.close()
    return db_path


if __name__ == "__main__":
    print(f"Built {build_warehouse()}")
