"""Response models for the HSF API (P1-59).

Every route declares one, so /docs documents each payload and iOS/Android/web
clients can be generated from the OpenAPI schema.
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field


class ValidationErrorResponse(BaseModel):
    detail: Union[str, List[Dict[str, Any]]]
    code: Optional[str] = None
    fields: Dict[str, str] = Field(default_factory=dict)
    request_id: Optional[str] = None


class Health(BaseModel):
    ok: bool


class BillingStatus(BaseModel):
    status: str = "unknown"
    plan: Optional[Literal["basic", "pro", "premium", "admin"]] = None
    interval: Optional[Literal["month", "year"]] = None
    amount: Optional[int] = None
    currency: Optional[str] = None
    renewal_at: Optional[str] = None
    cancellation_at: Optional[str] = None
    cancel_at_period_end: bool = False
    checked_at: Optional[str] = None
    test_mode: Optional[bool] = None
    sync_state: Literal["confirmed", "pending", "needs_attention", "unavailable"] = "pending"
    message: str
    grace_ends_at: Optional[str] = None
    checkout_pending: bool = False
    checkout_url: Optional[str] = None


class BillingFailure(BaseModel):
    event_type: str
    code: str
    at: str


class AdminBilling(BaseModel):
    mode: Literal["test", "live", "unknown", "external"]
    prices_configured: Dict[str, bool]
    prices_valid: Dict[str, bool]
    webhook_configured: bool
    webhook_check_available: bool
    last_webhook_at: Optional[str] = None
    failed_syncs: int = 0
    webhook_failures: List[BillingFailure] = Field(default_factory=list)


class KeyValueStatus(BaseModel):
    configured: bool = Field(description="REDIS_URL is set")
    ok: Optional[bool] = Field(default=None, description="It answered a ping; null when not configured")
    ping_ms: Optional[float] = None


class Ready(BaseModel):
    ok: bool
    database: Literal["ok"]
    stale: Optional[bool] = None
    build: Optional[str] = None


class ReadinessDiagnostics(BaseModel):
    ok: bool
    database: Literal["ok"]
    db_ping_ms: Optional[float] = Field(default=None, description=(
        "One SELECT 1 through the pool, in ms. A few ms means the API and database share a "
        "region; tens of ms means they don't"))
    latest_scan_at: Optional[str] = Field(default=None, description="Latest market scan (ISO); null when none")
    scan_age_minutes: Optional[float] = None
    stale: Optional[bool] = Field(default=None, description="A scheduled full-market scan was missed (see Market.stale)")
    expected_scan_at: Optional[str] = Field(default=None, description="When stale: the missed scan slot (ISO)")
    rss_mb: Optional[float] = Field(default=None, description="API memory in use now (MB)")
    rss_peak_mb: Optional[float] = Field(default=None, description="Highest API memory seen since the last restart (MB)")
    container_mb: Optional[float] = Field(default=None, description=(
        "Container memory now, as Render measures it (MB); rss_mb also counts shared libraries"))
    container_peak_mb: Optional[float] = Field(default=None, description=(
        "Highest container memory since the last restart (MB); memory_warning uses this when present"))
    price_cache_entries: Optional[int] = Field(default=None, description="Price frames held in memory now")
    cache_counts: Optional[Dict[str, int]] = Field(default=None, description=(
        "Aggregate result-cache counts (caches, entries, loads, refreshes); no keys or user data"))
    memory_limit_mb: Optional[float] = Field(default=None, description="The instance's memory limit (MB)")
    memory_warn_mb: Optional[float] = Field(default=None, description="memory_warning turns on at this peak (MB)")
    memory_warning: Optional[bool] = Field(default=None, description=(
        "The peak (container_peak_mb, else rss_peak_mb) reached memory_warn_mb: close to the limit, where Render restarts the API"))
    key_value: Optional["KeyValueStatus"] = Field(default=None, description=(
        "Render Key Value (shared rate limits and lookups). Informational: without it each "
        "instance counts in memory"))
    build: Optional[str] = Field(default=None, description=(
        "Git commit this API was deployed from (Render's RENDER_GIT_COMMIT, first 12 characters); "
        "the post-promote live check waits for it to match"))


class TokenPair(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(description="Access token lifetime in seconds")
    refresh_token: str = Field(description="Single use; POST /v1/auth/refresh returns a new one")


class BillingAttention(BaseModel):
    state: Literal["past_due"]
    grace_ends_at: Optional[str] = Field(default=None, description="Paid access ends then unless the card is updated (ISO)")


class Me(BaseModel):
    email: str
    name: Optional[str] = None
    plan: Literal["basic", "pro", "premium", "admin"]
    plan_label: str = Field(description="Customer-facing name, e.g. Starter, Pro")
    is_admin: bool
    alert_limit: int
    email_verified: bool = Field(default=True, description="False until the emailed link is used; needed to upgrade and for email alerts")
    entitlements: Dict[str, bool] = Field(description="Feature flags, e.g. can_day_trader, can_ai_notes")
    pro_trial_until: Optional[str] = Field(default=None, description="Set while a free Pro month from an invite is running")
    billing_attention: Optional[BillingAttention] = Field(default=None, description=(
        "Set while the last charge for a paid plan failed (the app shows an 'update your card' banner)"))
    terms_published: bool = Field(default=False, description="The Terms of Service are live (upgrade buttons link them)")
    founder_tier: Optional[Literal["founder_pro", "founder_elite"]] = Field(
        default=None, description="Set while a Founding 100 membership is active")


class Referrals(BaseModel):
    code: str = Field(description="Your invite code")
    path: str = Field(description="Sign-up path with your code, e.g. /signup?ref=abc23def")
    signed_up: int = Field(description="Accounts created with your link")
    verified: int = Field(description="Of those, accounts that confirmed their email (each earned you both a trial)")
    reward_days: int = Field(description="Days of Pro each of you gets per verified invite (0 = no trial right now)")
    pro_trial_until: Optional[str] = None


class DataFreshness(BaseModel):
    state: Literal["fresh", "stale", "partial", "unavailable"]
    scan_state: Literal["fresh", "stale", "partial", "unavailable"]
    market_data_state: Literal["fresh", "stale", "partial", "unavailable"]
    last_successful_scan_at: Optional[str] = None
    scan_completed_at: Optional[str] = None
    market_data_at: Optional[str] = None
    expected_scan_at: Optional[str] = None
    calendar_covered: bool
    checked_at: str
    timestamp_basis: Literal["saved_scan"]
    market_data_note: Optional[str] = None


class Market(BaseModel):
    freshness: Optional[DataFreshness] = Field(default=None, description='Scan and underlying-data freshness; missing source times stay null')
    phase: Literal["premarket", "open", "afterhours", "closed"]
    latest_scan_at: Optional[str] = Field(default=None, description="Latest full-market scan (ISO); null when none")
    stale: Optional[bool] = Field(default=None, description=(
        "True when a scheduled full-market scan was missed, so the data is older than the schedule "
        "promises; null when unknown. Overnight, weekends and holidays alone are never stale."))
    expected_scan_at: Optional[str] = Field(default=None, description="When stale: the missed scan slot (ISO)")


class Mover(BaseModel):
    ticker: str
    pct: Optional[float] = Field(default=None, description="Move in percent vs the previous close")
    last: Optional[float] = None
    score: Optional[int] = Field(default=None, description="HSF Score when the name qualifies")


class SessionCard(BaseModel):
    """Before the open (shown 8:35-10:30 ET) / After the close. Pro+; below Pro `locked`
    is true and `movers` empty."""
    scan_at: Optional[str] = Field(default=None, description="ISO time of the session scan")
    locked: bool
    movers: List[Mover] = []


class SetupRuleCheck(BaseModel):
    label: str = Field(description="The rule in plain words")
    passed: Optional[bool] = Field(default=None, description="True/False; null when the scan lacked the number")
    value: Optional[str] = Field(default=None, description="The actual number behind the rule, formatted")


class NamedSetup(BaseModel):
    id: str = Field(description="breakout, pullback, gap_and_go, coiled, golden_cross or oversold_bounce")
    name: str
    summary: str = Field(description="The setup in one sentence")
    matched: bool = True
    rules: List[SetupRuleCheck] = []


class SetupConditionRow(BaseModel):
    condition: Literal["trending_up", "choppy", "risk_off"]
    label: str
    picks: int
    matured: int
    enough_data: bool = Field(description="At least min_picks matured picks in this condition; below that the numbers are null")
    avg_return_5d: Optional[float] = None
    avg_vs_spy_5d: Optional[float] = None
    up_rate: Optional[float] = None
    hit_rate: Optional[float] = None


class SetupRecordRow(BaseModel):
    id: str
    name: str
    summary: str
    rules: List[str] = []
    picks: int = Field(description="Sightings: each stock once per setup per trading day")
    matured: int = Field(description="Picks whose 5 trading days are over")
    pending: int
    recomputed: int = Field(default=0, description="Picks rebuilt from saved past scans rather than tagged live")
    enough_data: bool = Field(description="At least min_picks matured picks; below that the numbers are null")
    hit_rate: Optional[float] = Field(default=None, description="% of matured picks whose best high reached +4% within 5 days")
    avg_return_5d: Optional[float] = Field(default=None, description="Average close-to-close move over 5 trading days, %")
    median_return_5d: Optional[float] = None
    avg_vs_spy_5d: Optional[float] = Field(default=None, description="Average 5-day move minus SPY's over the same days, points")
    up_rate: Optional[float] = Field(default=None, description="% of matured picks up after 5 days")
    worst_5pct: Optional[float] = Field(default=None, description="5th percentile of the 5-day move, %")
    worst: Optional[float] = None
    dip_median: Optional[float] = Field(default=None, description="Median lowest low within 5 days vs entry, % (negative = went against you)")
    dip_4_rate: Optional[float] = Field(default=None, description="% of matured picks whose low went 4% or more under entry within 5 days")
    dip_8_rate: Optional[float] = Field(default=None, description="% of matured picks whose low went 8% or more under entry within 5 days")
    winner_dip_p80: Optional[float] = Field(default=None, description="Among picks up after 5 days, 4 in 5 never dipped further than this, %")
    first_day: Optional[str] = None
    last_day: Optional[str] = None
    by_condition: Optional[List[SetupConditionRow]] = Field(
        default=None, description="The record split by market condition at the close before each pick; null when SPY history is unavailable")


class SectorStrengthRow(BaseModel):
    sector: str = Field(description="Sector name as on stock pages (Nasdaq screener)")
    etf: str = Field(description="SPDR sector ETF used for it")
    label: str
    return_20d: float = Field(description="ETF's move over the last 20 sessions, %")
    vs_spy_20d: float = Field(description="return_20d minus SPY's over the same sessions, points")
    rank: int = Field(description="1 = strongest of the sectors listed")


class SectorStrength(BaseModel):
    available: bool
    as_of: Optional[str] = None
    lookback: int = 20
    spy_return_20d: Optional[float] = None
    count: int = 0
    sectors: List[SectorStrengthRow] = []


class TickerSetupCheck(BaseModel):
    id: str
    name: str
    summary: str
    matched: bool
    passed: int = Field(description="Rules that passed")
    total: int
    rules: List[SetupRuleCheck] = []


class TickerSetupName(BaseModel):
    id: str
    name: str


class TickerSetupRecord(BaseModel):
    id: str
    name: str
    summary: str
    picks: int
    matured: int
    enough_data: bool
    avg_return_5d: Optional[float] = None
    avg_vs_spy_5d: Optional[float] = None
    up_rate: Optional[float] = None
    hit_rate: Optional[float] = None
    worst_5pct: Optional[float] = None
    dip_median: Optional[float] = None
    first_day: Optional[str] = None


class TickerPastSetup(BaseModel):
    day: Optional[str] = None
    setup: str
    setup_name: str
    price: Optional[float] = Field(default=None, description="Price at the scan that first saw it that day")
    matured: bool = Field(description="Its 5 trading days are over")
    return_5d: Optional[float] = None
    vs_spy_5d: Optional[float] = None
    dip_5d: Optional[float] = Field(default=None, description="Deepest low within the 5 days, % from the entry")


class TickerOwnSummary(BaseModel):
    picks: int = 0
    matured: int = 0
    up: int = 0
    avg_return_5d: Optional[float] = None
    first_day: Optional[str] = None
    last_day: Optional[str] = None


class TickerCondition(BaseModel):
    available: bool
    condition: Optional[str] = None
    label: Optional[str] = None


class TickerSectorStrength(BaseModel):
    etf: str
    label: str
    vs_spy_20d: float
    rank: int
    count: Optional[int] = None


class TickerRelated(BaseModel):
    sector: List[str] = Field(default=[], description="Other stocks in its sector with setup history")
    setup: List[str] = Field(default=[], description="Other stocks matching its first setup in the latest scan")


class PublicTickerPage(BaseModel):
    ticker: str
    name: Optional[str] = None
    sector: Optional[str] = None
    industry: Optional[str] = None
    market_cap: Optional[float] = None
    size: Optional[str] = None
    price: Optional[float] = None
    change_pct: Optional[float] = None
    price_from_scan: bool = False
    scan_at: Optional[str] = None
    in_latest_scan: bool
    rules_version: str
    checks: List[TickerSetupCheck] = Field(default=[], description="All six setups checked on its latest scan row, matched first")
    matched: List[TickerSetupName] = []
    records: List[TickerSetupRecord] = Field(default=[], description="Each matched setup's record across all stocks")
    past: List[TickerPastSetup] = Field(default=[], description="Its own past setup sightings, newest first, losers included")
    own: TickerOwnSummary
    condition: TickerCondition
    sector_strength: Optional[TickerSectorStrength] = None
    next_earnings: Optional[str] = None
    related: TickerRelated
    indexable: bool = Field(description="Has setup history or a row in the latest scan; otherwise the page is noindex")
    generated_at: Optional[str] = None


class TickerIndexRow(BaseModel):
    ticker: str
    picks: int
    last_day: Optional[str] = None
    sector: Optional[str] = None
    today: List[str] = Field(default=[], description="Setup ids it matches in the latest scan")


class PublicTickerIndex(BaseModel):
    scan_at: Optional[str] = None
    count: int
    tickers: List[TickerIndexRow] = []
    generated_at: Optional[str] = None


class MarketDayPick(BaseModel):
    ticker: str
    price: Optional[float] = Field(default=None, description="Price at the scan that first saw it that day")
    matured: bool = Field(description="Its 5 trading days are over")
    return_5d: Optional[float] = None
    vs_spy_5d: Optional[float] = None
    dip_5d: Optional[float] = Field(default=None, description="Deepest low within the 5 days, % from the entry")
    live: bool = Field(description="Tagged by the scan itself, not by running the rules later")


class MarketDaySetup(BaseModel):
    id: str
    name: str
    summary: str
    count: int
    matured: int
    up: int
    beat_spy: int
    avg_return_5d: Optional[float] = None
    avg_vs_spy_5d: Optional[float] = None
    picks: List[MarketDayPick] = Field(default=[], description="Best 5-day move first, unfinished picks last; losers included")


class MarketDayIndexMove(BaseModel):
    ticker: str
    close: float
    chg_pct: float


class PublicMarketDay(BaseModel):
    day: str
    rules_version: str
    condition: TickerCondition = Field(description="Market condition going into the day (the previous close)")
    indexes: List[MarketDayIndexMove] = []
    setups: List[MarketDaySetup] = []
    picks: int
    stocks: int
    matured: int
    beat_spy: int
    trailed_spy: int
    backfilled: bool = Field(description="Some picks were found by running the rules over the saved scan later")
    live_since: Optional[str] = Field(default=None, description="First day setups were tagged live")
    previous_day: Optional[str] = None
    next_day: Optional[str] = None
    week: Optional[str] = Field(default=None, description="Its published weekly recap, e.g. 2026-W51")
    generated_at: Optional[str] = None


class MarketDayIndexRow(BaseModel):
    day: str
    picks: int
    matured: int
    live: int


class PublicMarketDayIndex(BaseModel):
    count: int
    days: List[MarketDayIndexRow] = Field(default=[], description="Newest first")
    live_since: Optional[str] = None
    generated_at: Optional[str] = None


class SetupRecord(BaseModel):
    rules_version: str
    min_picks: int
    hit_threshold_pct: float
    horizon_days: int
    setups: List[SetupRecordRow] = []
    generated_at: Optional[str] = None


class Setup(BaseModel):
    ticker: str
    score: int
    primary_setup: Optional[str] = None
    status: Optional[str] = None
    n_signals: Optional[int] = None
    last: Optional[float] = None
    chg_pct: Optional[float] = None
    gap_pct: Optional[float] = None
    rvol: Optional[float] = None
    prob: Optional[float] = Field(default=None, description="PreBreakout model output; null below Premium")
    named_setups: Optional[List[NamedSetup]] = Field(default=None, description=(
        "Named rules-based setups this stock matches in the scan, each with its rule checklist (scan.setups)"))


class TopSetups(BaseModel):
    state: Literal["qualifying", "no_qualifying", "empty_scan"]
    threshold: Optional[int] = None
    scan_at: Optional[str] = None
    setups: List[Setup] = Field(default=[], description="Strong setups, HSF `threshold`+")
    ranked_floor: Optional[int] = Field(default=None, description="HSF floor of `also_ranked` (the ranked list, 40)")
    also_ranked: List[Setup] = Field(default=[], description="Next ranked names filling the card to 10 when fewer are strong")
    etfs: List[Setup] = Field(default=[], description="The best few ranked ETFs (HSF 40+); setups and also_ranked are stocks only")


class Standout(BaseModel):
    ticker: str
    score: int
    setup: Optional[str] = None


class Recap(BaseModel):
    day: str = Field(description="ET date of the recapped session (YYYY-MM-DD)")
    title: str
    scans: int = Field(description="Full-market scans that day")
    premarket_scans: int = 0
    postmarket_scans: int = 0
    entered: List[str] = Field(default=[], description="'TICKER (score)', HSF 40+, strongest first")
    left: List[str] = []
    standouts: List[Standout] = []


class SectionError(BaseModel):
    section: str
    error: str = Field(description="Error type only, never details")


class SystemStatus(BaseModel):
    level: Literal["ok", "limited", "issue", "unknown"]
    label: str = Field(description="Operational, Limited, Service issue or Status unavailable")


class IndexQuote(BaseModel):
    symbol: str = Field(description="SPY or QQQ")
    label: str
    last: float
    chg_pct: Optional[float] = Field(default=None, description="Percent vs the previous close")


class ScanLeader(BaseModel):
    ticker: str
    chg_pct: Optional[float] = Field(default=None, description="Percent vs the previous close, from the scan")
    last: Optional[float] = None
    volume: Optional[float] = Field(default=None, description="Shares traded in the session, from the scan")


class TapeQuote(BaseModel):
    symbol: str
    last: float
    chg_pct: Optional[float] = Field(default=None, description="Percent vs the previous close")


class Tape(BaseModel):
    """The scrolling price strip: market ETFs and a few large caps."""
    quotes: List[TapeQuote] = Field(default=[], description="In display order; empty when no quote is available")
    phase: Optional[Literal["premarket", "open", "afterhours", "closed"]] = Field(
        default=None, description="U.S. equity session right now (ET, holiday-aware); null when unknown")


class Snapshot(BaseModel):
    """The status strip and market snapshot (the Streamlit app's trust banner and
    "Today's Market Snapshot"). Each field is null when its source isn't available."""
    universe_symbols: Optional[int] = Field(default=None, description="Tradable U.S. stocks in the scan universe")
    ranked_count: Optional[int] = Field(default=None, description="Results in the latest full-market scan")
    status: SystemStatus
    indices: List[IndexQuote] = Field(default=[], description="SPY and QQQ; empty when no quote is available")
    top_gainer: Optional[ScanLeader] = Field(default=None, description="Biggest gain among the latest full-market scan's ranked results (not the whole market)")
    most_active: Optional[ScanLeader] = Field(default=None, description="Most shares traded among the latest full-market scan's ranked results (not the whole market)")
    volume_feed: Optional[str] = Field(default=None, description="Market-data feed behind volume figures: 'iex' counts IEX exchange trades only (a small share of U.S. volume), 'sip' is consolidated")


class ScoredTicker(BaseModel):
    ticker: str
    score: Optional[int] = Field(default=None, description="HSF Score in the latest market scan; null when it doesn't qualify")


class NewSince(BaseModel):
    marker: Optional[str] = Field(default=None, description="Store this and send it back as seen:baseline on the next visit")
    baseline_scan_at: Optional[str] = Field(default=None, description="The scan the latest one was compared with; null on a first visit")
    tickers: List[ScoredTicker] = Field(default=[], description="Names new in the latest market scan, strongest first (at most 50)")
    total: int = 0


class WatchlistCounts(BaseModel):
    tracked: int
    needs_attention: int
    strengthening: int
    fading: int


class WatchlistToday(BaseModel):
    watchlist_id: Optional[int] = Field(default=None, description="The default watchlist; null when the user has none")
    name: Optional[str] = None
    summary: Optional[WatchlistCounts] = Field(default=None, description="Across all the user's watchlists, as in the Streamlit app")
    in_scan: List[ScoredTicker] = Field(default=[], description="Watched names in the latest market scan, strongest first")
    missing: List[str] = Field(default=[], description="Watched names not in the latest market scan")


class TodayPersonal(BaseModel):
    new_since: Optional[NewSince] = None
    watchlist: Optional[WatchlistToday] = None
    errors: List[SectionError] = []


class SetupMixRow(BaseModel):
    signal: str = Field(description="Scanner filter id (/scanner?signal=<id>)")
    label: str
    count: int = Field(description="Setups in the latest scan carrying this signal")
    top_ticker: Optional[str] = Field(default=None, description="Highest HSF Score among them")
    top_score: Optional[int] = None


class SetupMix(BaseModel):
    scan_at: Optional[str] = None
    total: int = Field(description="Setups in the latest scan; a name can carry several signals")
    rows: List[SetupMixRow] = []


class Today(BaseModel):
    as_of: str
    market: Market
    before_open: Optional[SessionCard] = None
    top_setups: Optional[TopSetups] = None
    after_close: Optional[SessionCard] = None
    recap: Optional[Recap] = None
    snapshot: Optional[Snapshot] = None
    setup_mix: Optional[SetupMix] = None
    errors: List[SectionError] = []


# ---- step 5: scans and stock detail --------------------------------------------------------------
class IndicatorEvidence(BaseModel):
    history_bars: Optional[int] = Field(None, description="Number of daily bars used in this calculation")
    history_start: Optional[str] = Field(None, description="First daily bar used to seed indicator smoothing")
    rule_version: str
    bar_date: Optional[str] = None
    rsi_14: Optional[float] = None
    rsi_previous: Optional[float] = None
    prior_5_rsi_low: Optional[float] = None
    prior_5_rsi_low_date: Optional[str] = None
    close: Optional[float] = None
    previous_close: Optional[float] = None
    change_pct: Optional[float] = None
    relative_volume: Optional[float] = None
    sma50: Optional[float] = None
    rebound_candidate: bool
    momentum_recovery: bool
    uptrend_pullback: bool
    macd_line: Optional[float] = None
    macd_signal: Optional[float] = None
    macd_histogram: Optional[float] = None
    macd_previous_histogram: Optional[float] = None
    macd_bullish_cross: bool
    macd_above_signal: bool


class Pickup(BaseModel):
    at: str = Field(description=(
        "ISO time of the scan that picked the stock up: the first scan of its current unbroken run of "
        "full-market scans (as exact as the scan schedule, about hourly in market hours)"))
    price: Optional[float] = Field(default=None, description="Last price in that scan")
    rank: Optional[int] = Field(default=None, description="HSF rank in that scan (1 = best)")
    open_ended: bool = Field(default=False, description=(
        "True when the stock is in every scan HSF keeps for this (about two sessions), so it was "
        "picked up at or before `at`"))
    spotted_at: Optional[str] = Field(default=None, description=(
        "When Day Trader's Moving now first spotted the stock on the ET day of `at` (ISO); display only"))
    spotted_price: Optional[float] = Field(default=None, description="Price when Moving now spotted it")


class ScanSetup(Setup):
    indicator_evidence: Optional[IndicatorEvidence] = None
    rsi_14: Optional[float] = None
    rebound_candidate: Optional[bool] = None
    signals: List[str] = []
    fading: bool = False
    breakout_score: Optional[float] = None
    prob_rank: Optional[int] = Field(default=None, description=(
        "Premium. Where the raw PreBreakout model score sits among this scan's setups, as "
        "'top N%' (1 = strongest). Tells apart names that share the calibrated floor in prob."))
    rank: Optional[int] = Field(default=None, description="Position in the whole latest scan's HSF ranking (1 = best)")
    previous_rank: Optional[int] = Field(default=None, description=(
        "Position in the scan before; null when the name wasn't ranked then (new) or there is no earlier scan "
        "(see LatestScan.previous_scan_at)"))
    sector: Optional[str] = Field(default=None, description="Sector from Nasdaq's stock screener; null when unknown")
    market_cap: Optional[float] = Field(default=None, description="Market cap in dollars from Nasdaq's stock screener; null when unknown")
    pickup: Optional[Pickup] = Field(default=None, description="When HSF picked this stock up; null when unknown")
    rs_10d: Optional[float] = Field(default=None, description=(
        "Relative strength: 10-session return minus SPY's over the same dates, percentage points"))
    rs_20d: Optional[float] = Field(default=None, description=(
        "Relative strength: 20-session return minus SPY's over the same dates, percentage points"))
    rs_line_high: Optional[bool] = Field(default=None, description=(
        "The stock/SPY line is at its highest of the last 50 sessions (outpacing the market)"))


class SectorCount(BaseModel):
    sector: str
    count: int


class NamedSetupCount(BaseModel):
    id: str
    name: str
    count: int = Field(description="Rows the plan sees that match this setup (before the setup filter)")


class LatestScan(BaseModel):
    freshness: Optional[DataFreshness] = None
    scan_at: Optional[str] = Field(default=None, description="ISO time of the market scan; null when none exists")
    total: int = Field(description="Setups matching the filters, before the plan cap")
    scan_total: Optional[int] = Field(default=None, description="Setups in the scan before any filter (signal, score floor)")
    max_results: int = Field(description="Rows this plan sees (Starter 25, Pro 100, Premium 200)")
    limited: bool = Field(description="True when the plan cap hides some matching setups")
    stale: Optional[bool] = Field(default=None, description="A scheduled full-market scan was missed (see Market.stale)")
    previous_scan_at: Optional[str] = Field(default=None, description=(
        "ISO time of the scan that previous_rank compares with; null when there is none (no row is new then)"))
    sectors: List[SectorCount] = Field(default=[], description=(
        "Sectors among the plan's rows that pass the other filters, most first; the Sector filter's choices"))
    named_setup_counts: Optional[List[NamedSetupCount]] = Field(default=None, description=(
        "Each named setup with how many of the plan's rows match it; the Setup filter's choices"))
    setups: List[ScanSetup] = []


class EarningsSetup(BaseModel):
    ticker: str
    score: Optional[int] = Field(default=None, description="HSF Score; null when the name did not rank in the scan")
    rank: Optional[int] = Field(default=None, description="Position in the latest scan's HSF ranking")
    ranked: bool = True
    primary_setup: Optional[str] = None
    status: Optional[str] = None
    n_signals: Optional[int] = None
    signals: List[str] = []
    fading: bool = False
    last: Optional[float] = None
    chg_pct: Optional[float] = None
    gap_pct: Optional[float] = None
    rvol: Optional[float] = None
    prob: Optional[float] = Field(default=None, description="PreBreakout model output; null below Premium")
    earnings_date: str = Field(description="YYYY-MM-DD")
    days_until: int = Field(description="Days from today's ET date")
    time: Optional[str] = Field(default=None, description="bmo (before open) / amc (after close) / … when known")
    on_watchlist: bool = False
    score_source: Optional[Literal["scan", "custom", "auto"]] = Field(
        default=None, description="scan: the latest market scan ranked it; custom: scored by your recent earnings "
                                  "scan (custom_scan_at); auto: Premium, scored by the scheduled pass over every "
                                  "reporter (auto_scored_at); null: not scored (last/chg_pct/gap_pct are live quotes)")


class EarningsScan(BaseModel):
    window: Literal["today", "tomorrow", "week"]
    start: str = Field(description="First ET day of the window (YYYY-MM-DD)")
    end: str = Field(description="Last ET day of the window (YYYY-MM-DD)")
    freshness: Optional[DataFreshness] = None
    scan_at: Optional[str] = None
    stale: Optional[bool] = None
    total: int = Field(description="Ranked setups that report in the window, before the plan cap")
    unranked_total: int = Field(description="Names that report in the window but did not rank in the scan")
    unranked_shown: Optional[int] = Field(default=None, description="With include_unranked: how many of those are "
                                          "in setups (the plan cap, or EARNINGS_UNRANKED_PREMIUM on Premium)")
    max_results: int
    custom_scan_id: Optional[str] = Field(default=None, description="Your earnings scan whose scores fill unranked names")
    custom_scan_at: Optional[str] = Field(default=None, description="When that scan finished (ISO)")
    auto_scored_at: Optional[str] = Field(default=None, description="Premium: when the scheduled scan last scored "
                                          "every reporter (ISO); null when not on the plan or no pass yet")
    limited: bool
    setups: List[EarningsSetup] = []


class ScoreMover(BaseModel):
    ticker: str
    score: int = Field(description="HSF Score in the latest scan")
    previous_score: int = Field(description="HSF Score in the scan before")
    change: int = Field(description="score - previous_score")
    rank: int
    previous_rank: int
    setup: Optional[str] = None
    last: Optional[float] = None
    chg_pct: Optional[float] = None


class ScoreMovers(BaseModel):
    scan_at: Optional[str] = Field(default=None, description="The latest full-market scan")
    previous_scan_at: Optional[str] = Field(default=None, description="The scan it is compared with")
    max_results: int = Field(description="The plan's Scanner row cap; movers stay inside it")
    rising: List[ScoreMover] = []
    falling: List[ScoreMover] = []


class LifecycleEvent(BaseModel):
    time: Optional[str] = None
    score: Optional[int] = None
    status: Optional[str] = None
    label: Optional[str] = None
    movement: Optional[str] = None
    delta: Optional[int] = None
    signals: List[str] = []
    signals_added: List[str] = []
    signals_removed: List[str] = []


class Bar(BaseModel):
    date: str
    open: Optional[float] = None
    high: Optional[float] = None
    low: Optional[float] = None
    close: float
    volume: Optional[float] = None
    ema9: Optional[float] = Field(None, description="EMA 9 of closes (the scanner's golden cross fast line)")
    ema21: Optional[float] = Field(None, description="EMA 21 of closes (the golden cross slow line)")
    sma20: Optional[float] = Field(None, description="20-day simple moving average of closes")
    sma50: Optional[float] = Field(None, description="50-day simple moving average of closes")


class WatchlistRef(BaseModel):
    id: int
    name: str


class Alert(BaseModel):
    id: int
    type: Literal["breakout", "watchlist", "price", "move", "rvol", "trigger", "ema_cross", "ewo_cross"]
    ticker: Optional[str] = None
    threshold: Optional[float] = None
    direction: Optional[str] = None
    watchlist_only: bool = False
    enabled: bool
    last_fired_at: Optional[str] = None
    created_at: Optional[str] = None


class CompanyFacts(BaseModel):
    sector: Optional[str] = None
    industry: Optional[str] = None
    market_cap: Optional[float] = Field(default=None, description="Dollars, from Nasdaq's stock screener (refreshed weekly)")
    size: Optional[str] = Field(default=None, description="Micro, Small, Mid, Large or Mega cap")


class StockDetail(BaseModel):
    indicator_evidence: Optional[IndicatorEvidence] = None
    company: Optional[CompanyFacts] = Field(default=None, description="Sector, industry and market cap; null when unknown")
    ticker: str
    rvol: Optional[float] = Field(default=None, description="Relative volume in the displayed market scan")
    rs_10d: Optional[float] = Field(default=None, description=(
        "10-session return minus SPY's, percentage points, from the latest scan; null when not in it"))
    rs_20d: Optional[float] = Field(default=None, description=(
        "20-session return minus SPY's, percentage points, from the latest scan; null when not in it"))
    rs_line_high: Optional[bool] = Field(default=None, description=(
        "Stock/SPY line at its highest of the last 50 sessions in the latest scan; null when unknown"))
    scan_at: Optional[str] = Field(default=None, description="Latest market scan used")
    in_latest_scan: bool = Field(description="The ticker had at least one row in that scan")
    has_setup: bool = Field(description="It qualifies as an HSF setup (or has a recent recorded score)")
    from_history: bool = Field(description="Score comes from the last recorded observation, not the latest scan")
    price: Optional[float] = None
    change_pct: Optional[float] = None
    hsf_score: Optional[int] = None
    status: Optional[str] = None
    primary_setup: Optional[str] = None
    signals: List[str] = []
    score_components: Optional[Dict[str, float]] = None
    movement: Optional[str] = Field(default=None, description="RISING, FALLING, UNCHANGED, NEW, NO_BASELINE or VERSION_CHANGED")
    score_change: Optional[int] = None
    reasons: List[str] = []
    risks: List[str] = []
    watch_next: List[str] = []
    breakout_score: Optional[float] = None
    prob: Optional[float] = Field(default=None, description="PreBreakout model output; null below Premium")
    earnings_days: Optional[int] = None
    history_summary: Optional[Dict[str, Any]] = None
    historical_context: Optional[Dict[str, Any]] = Field(default=None, description="Matured outcomes for this score range")
    outcome_cohort: Optional[Dict[str, Any]] = None
    historical_locked: bool = Field(default=False, description="True below Pro: historical research "
                                    "(history_summary, historical_context, outcome_cohort) is a Pro feature")
    lifecycle: List[LifecycleEvent] = []
    pickup: Optional[Pickup] = Field(default=None, description=(
        "When HSF picked this stock up; null when it isn't in the latest scan or that's unknown"))
    bars: List[Bar] = Field(default=[], description="Daily bars cached by the scans, oldest first (up to 120)")
    bars_as_of: Optional[str] = None
    volume_feed: Optional[str] = Field(default=None, description="Market-data feed behind bar volume: 'iex' counts IEX exchange trades only, 'sip' is consolidated")
    watchlists: List[WatchlistRef] = Field(default=[], description="Your watchlists that hold this ticker")
    alerts: List[Alert] = Field(default=[], description="Your alerts on this ticker")


# ---- step 6: watchlists and alerts ---------------------------------------------------------------
class Watchlist(BaseModel):
    id: int
    name: str
    is_default: bool
    symbol_count: int
    pinned: bool = Field(default=False, description="Pinned lists sit at the top of the Watchlists page")
    archived: bool = Field(default=False, description="Archived: kept with its tickers, folded away on the Watchlists page. The default list is never archived.")
    archived_at: Optional[str] = None


class WatchlistItem(BaseModel):
    ticker: str
    added_at: Optional[str] = None
    price_when_added: Optional[float] = None
    note: Optional[str] = None


class WatchlistScanState(ScanSetup):
    """The ticker's row in the latest market scan's ranked setups."""
    rank: int = Field(description="Position in that scan's ranked setups (1 = top)")


class WatchlistItemDetail(WatchlistItem):
    latest: Optional[WatchlistScanState] = Field(default=None, description=(
        "GET /v1/watchlists/{id} only: the ticker's row in the latest market scan; null when it "
        "isn't a ranked setup there (or the scan couldn't be read)"))
    auto: Optional[ScanSetup] = Field(default=None, description=(
        "GET only, Premium (can_watchlist_autoscore): when latest is null, the ticker's row from the "
        "scheduled scan's auto-score pass over unranked watchlist stocks (auto_scored_at); null if not scored"))


class WatchlistDetail(Watchlist):
    items: List[WatchlistItemDetail] = []
    scan_at: Optional[str] = Field(default=None, description="GET only: the market scan behind items[].latest")
    scan_total: Optional[int] = Field(default=None, description="GET only: ranked setups in that scan")
    stale: Optional[bool] = Field(default=None, description="GET only: a scheduled scan was missed (see Market.stale)")
    auto_scored_at: Optional[str] = Field(default=None, description="GET only, Premium: when the auto-score pass behind items[].auto ran")


class TickersRemoved(BaseModel):
    removed: List[str] = []
    missing: List[str] = Field(default=[], description="Not on the list; nothing to remove")


class TickersCopied(BaseModel):
    copied: List[str] = Field(default=[], description="Added to the other list, with their added date, price and note")
    already_present: List[str] = Field(default=[], description="The other list already had them; its row is kept")
    missing: List[str] = Field(default=[], description="Not on this list")
    moved: List[str] = Field(default=[], description="move=true: removed from this list")


class WatchlistMerged(WatchlistDetail):
    merged: int = Field(default=0, description="Tickers copied in from the merged list (ones already here are kept as they were)")


class TickersResult(BaseModel):
    added: List[str] = []
    already_present: List[str] = []
    invalid: List[str] = Field(default=[], description="Not valid ticker symbols; nothing was saved for them")


class Alerts(BaseModel):
    limit: int = Field(description="Alerts this plan may have (Starter 1, Pro 5, Premium 25)")
    used: int
    email_enabled: bool = Field(description="Pro+ get alert emails; everyone gets in-app alerts")
    summary: Dict[str, Any] = Field(default={}, description="UI summary: active, paused, fired_recently, by_type and delivery availability")
    alerts: List[Alert] = []


class AlertThreshold(BaseModel):
    min: float
    min_exclusive: bool = Field(description="True: the value must be greater than min (price); else at least min")
    max: float
    label: str
    default: Optional[float] = Field(default=None, description="The web form's starting value")


class AlertType(BaseModel):
    type: Literal["breakout", "watchlist", "price", "move", "rvol", "trigger", "ema_cross", "ewo_cross"]
    label: str
    description: str
    needs_ticker: bool
    threshold: Optional[AlertThreshold] = Field(default=None, description="Null when the type takes no threshold")
    directions: List[str] = Field(default=[], description="Allowed `direction` values; empty when not used")
    watchlist_only_option: bool = Field(description="True when `watchlist_only` applies (breakout)")


class AlertEvent(BaseModel):
    id: int = Field(description="Row id within its source; use event_id as a unique key")
    event_id: str = Field(description="Unique across sources: 'alert:<id>' or 'rule:<id>'")
    source: Literal["alert", "rule"] = Field(description="alert: a ticker alert (/v1/alerts); rule: an alert rule")
    alert_id: Optional[int] = None
    ticker: Optional[str] = None
    message: str
    fired_at: Optional[str] = Field(default=None, description="When it triggered (same as triggered_at)")
    triggered_at: Optional[str] = None
    rule_id: Optional[int] = None
    watchlist_id: Optional[int] = None
    rule_type: Optional[str] = None
    operator: Optional[str] = None
    threshold: Optional[float] = None
    trigger_value: Optional[float] = Field(default=None, description="The value that met the condition")
    previous_value: Optional[float] = Field(default=None, description="The rule's last seen value (transitions)")
    hsf_score: Optional[float] = None
    setup: Optional[str] = None
    market_data_as_of: Optional[str] = Field(default=None, description="Time of the market scan it was evaluated on")
    delivery: Dict[str, str] = Field(default={}, description=(
        "Per channel: delivered (in_app), sent, pending, failed (retried), skipped"))
    cursor: str = Field(description="Pass as ?cursor= to get the events after this one")


# ---- watchlist intelligence and alert rules ---------------------------------------------------------
class WatchlistIntelItem(BaseModel):
    ticker: str
    added_at: Optional[str] = None
    note: Optional[str] = None
    company_name: Optional[str] = Field(default=None, description="Not available from the scans yet (always null)")
    price: Optional[float] = Field(default=None, description="Last price in the latest market scan")
    price_change: Optional[float] = Field(default=None, description="Not available from the scans yet (always null)")
    price_change_pct: Optional[float] = None
    hsf_score: Optional[float] = Field(default=None, description="Null when the ticker isn't a ranked HSF setup")
    previous_hsf_score: Optional[float] = Field(default=None, description="In the previous market scan")
    score_change: Optional[float] = None
    rank: Optional[int] = Field(default=None, description="Position in the latest scan's ranked setups (1 = top)")
    previous_rank: Optional[int] = None
    rank_change: Optional[int] = Field(default=None, description="Places moved up since the previous scan (negative = down)")
    status: Optional[str] = None
    setup: Optional[str] = None
    signals: List[str] = []
    fading: Optional[bool] = None
    ranked: bool = Field(default=False, description="A ranked HSF setup in the latest scan")
    prebreakout: Optional[bool] = Field(default=None, description="Premium: the PreBreakout signal is on; null below Premium")
    prebreakout_score: Optional[float] = Field(default=None, description="Premium: PreBreakout probability %")
    prebreakout_rank_pct: Optional[float] = Field(default=None, description="Premium: 'top N%' of the model's scores")
    breakout_score: Optional[float] = None
    rvol: Optional[float] = Field(default=None, description="Volume vs 20-day average, from the scan")
    rsi: Optional[float] = Field(default=None, description="Not computed by the scans yet (always null)")
    ema_cross: Optional[Literal["golden", "death"]] = Field(default=None, description="EMA 9/21 cross state in the scan")
    in_latest_scan: bool
    freshness: Literal["fresh", "stale", "missing", "unavailable"] = Field(description=(
        "fresh: in the latest scan, which is on schedule; stale: a scheduled scan was missed; "
        "missing: not in the latest scan; unavailable: scan data couldn't be read"))
    active_alert_count: Optional[int] = Field(default=None, description=(
        "Enabled alert rules on this ticker or this watchlist, plus enabled ticker alerts"))


class Coverage(BaseModel):
    symbols: int
    enriched: int
    missing: int


class WatchlistIntelligence(BaseModel):
    watchlist_id: int
    name: str
    market_session: Literal["premarket", "open", "afterhours", "closed"]
    scan_available: bool
    last_scan_at: Optional[str] = None
    previous_scan_at: Optional[str] = None
    market_data_as_of: Optional[str] = Field(default=None, description="Prices and scores are as of this scan")
    stale: Optional[bool] = None
    scan_total: Optional[int] = None
    prebreakout_locked: bool
    coverage: Coverage
    unavailable_fields: List[str] = Field(description="Fields always null because no canonical source exists yet")
    items: List[WatchlistIntelItem] = []


class WatchlistPerfItem(BaseModel):
    ticker: str
    added_at: Optional[str] = None
    base_date: Optional[str] = Field(default=None, description="Day of the starting price")
    base_price: Optional[float] = None
    base_source: Optional[Literal["saved", "close"]] = Field(
        default=None, description="saved: the price stored when added; close: the last daily close at that time")
    since_first_bar: bool = Field(default=False, description="Added before the year of history: measured from its first bar")
    last: Optional[float] = None
    last_date: Optional[str] = None
    change_pct: Optional[float] = None
    benchmark_change_pct: Optional[float] = Field(default=None, description="SPY over the same span")
    vs_benchmark: Optional[float] = Field(default=None, description="change_pct - benchmark_change_pct, in points")
    sessions: Optional[int] = Field(default=None, description="Trading sessions since the starting price")


class PerfPick(BaseModel):
    ticker: str
    change_pct: float


class WatchlistPerfSummary(BaseModel):
    count: int
    up: int
    down: int
    avg_change_pct: float
    median_change_pct: float
    beat_benchmark: int
    compared: int
    best: PerfPick
    worst: PerfPick


class WatchlistPerformance(BaseModel):
    watchlist_id: Optional[int] = None
    name: Optional[str] = None
    benchmark: str = "SPY"
    as_of: Optional[str] = Field(default=None, description="Latest daily bar used")
    items: List[WatchlistPerfItem] = []
    summary: Optional[WatchlistPerfSummary] = None


class WatchlistChange(BaseModel):
    ticker: str
    event_type: str = Field(description="NEW_OPPORTUNITY, DROPPED, RISING, FALLING, STATUS_UPGRADE, STATUS_DOWNGRADE, "
                                        "FADING, SIGNAL_ADDED, SIGNAL_REMOVED")
    severity: Optional[str] = None
    previous_score: Optional[float] = None
    current_score: Optional[float] = None
    score_delta: Optional[float] = None
    previous_status: Optional[str] = None
    current_status: Optional[str] = None
    setup: Optional[str] = None
    signal: Optional[str] = Field(default=None, description="SIGNAL_ADDED/REMOVED: which signal (e.g. prebreakout)")
    previous_rank: Optional[int] = None
    rank: Optional[int] = None
    rank_change: Optional[int] = None
    source: Optional[Literal["scan", "auto"]] = Field(
        default=None, description="scan: the two latest market scans; auto (Premium): the two newest "
                                  "watchlist auto-score passes, for stocks neither scan ranked")


class WatchlistHeadline(BaseModel):
    ticker: str
    event_type: str


class WatchlistChanges(BaseModel):
    watchlist_id: int
    name: str
    last_scan_at: Optional[str] = None
    previous_scan_at: Optional[str] = None
    has_baseline: bool = Field(description="False until two market scans exist")
    changes: List[WatchlistChange] = []
    headline: List[WatchlistHeadline] = Field(default=[], description="The strongest change per ticker")
    alerts: List[AlertEvent] = Field(default=[], description="Your rule alerts on these tickers since the previous scan")
    summary: Dict[str, Any] = Field(default={}, description="UI summary counts for changes and alerts since the previous scan")
    auto_scored_at: Optional[str] = Field(default=None, description="Premium: the newest auto-score pass behind source=auto changes")
    previous_auto_scored_at: Optional[str] = Field(default=None, description="Premium: the auto-score pass it was compared with")


class AlertRule(BaseModel):
    id: int
    watchlist_id: Optional[int] = None
    ticker: Optional[str] = None
    rule_type: str
    operator: str
    threshold: Optional[float] = None
    value: Optional[str] = None
    enabled: bool
    delivery_channels: List[str]
    cooldown_seconds: int
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    last_evaluated_at: Optional[str] = None
    last_triggered_at: Optional[str] = None


class Capabilities(BaseModel):
    tier: str
    max_watchlists: int
    max_symbols_per_watchlist: Optional[int] = Field(default=None, description="Null: no plan limit is defined")
    max_symbols_per_request: int
    max_active_alerts: int = Field(description="Enabled alert rules plus enabled ticker alerts")
    alert_rule_types: List[str]
    delivery_channels: List[str]


class AlertRules(BaseModel):
    limit: int = Field(description="Active alerts this plan may have; rules and ticker alerts share it")
    used: int = Field(description="Enabled rules plus enabled ticker alerts")
    capabilities: Capabilities
    rules: List[AlertRule] = []


class RuleThreshold(BaseModel):
    min: float
    max: float
    default: Optional[float] = None


class AlertRuleType(BaseModel):
    type: str
    label: str
    description: str
    operator: str
    kind: Literal["level", "transition"]
    threshold: Optional[RuleThreshold] = None
    takes_value: bool = Field(description="SETUP_APPEARED: optional setup name, e.g. Breakout")
    scope: Literal["symbol", "market"] = Field(
        default="symbol", description="symbol: set a ticker or watchlist_id; market: the whole market (SCAN_MATCH)")
    default_cooldown_seconds: int
    available: bool = Field(description="False when the plan doesn't include it")


# ---- account step: sign-up, verification, passwords, preferences, billing -----------------------
class SignupResult(TokenPair):
    email: str
    verification_sent: bool = Field(description="False when email isn't configured; the account still works")


class HsfSignIn(BaseModel):
    """POST /v1/auth/hsf: signed in (a token pair), an existing HSF account to confirm with an emailed
    code, or a new person who still needs an HSF account."""
    status: Literal["signed_in", "confirm_email", "needs_signup"]
    email: str = Field(description="The HS Finest account's email")
    access_token: Optional[str] = None
    token_type: Literal["bearer"] = "bearer"
    expires_in: Optional[int] = None
    refresh_token: Optional[str] = None
    signup_ticket: Optional[str] = Field(default=None, description=(
        "needs_signup only: pass to POST /v1/auth/hsf/signup with accept_terms within 15 minutes"))
    connect_ticket: Optional[str] = Field(default=None, description=(
        "confirm_email only: pass to POST /v1/auth/hsf/connect with the emailed code within 15 minutes"))


class HsfSignupResult(TokenPair):
    email: str
    trial_ends: Optional[str] = Field(default=None, description="End of the free Pro trial that started, if one did")


class Message(BaseModel):
    ok: bool = True
    message: str


class EmailPrefs(BaseModel):
    digest: bool = Field(description="Morning market digest")
    evening: bool = Field(description="Evening market wrap")
    alerts: bool = Field(description="Alert emails")
    weekly: bool = Field(description="Saturday weekly recap")
    tips: bool = Field(description="First-week tips and the come-back email")
    earnings: bool = Field(default=True, description="Sunday earnings week ahead (Pro and up)")


class BillingLink(BaseModel):
    url: str = Field(description="Stripe-hosted page to open in the browser")
    mode: Literal["checkout", "portal"]


class Device(BaseModel):
    id: int = Field(description="Use with DELETE /v1/me/devices/{id}")
    provider: Literal["apns", "fcm", "expo", "webpush"]
    platform: Literal["ios", "android", "web"]
    device_name: Optional[str] = None
    app_version: Optional[str] = None
    created_at: Optional[str] = None
    last_seen_at: Optional[str] = None


class WebPushConfig(BaseModel):
    enabled: bool = Field(description="False until the server has VAPID keys")
    allowed: bool = Field(default=True, description="False when the account's plan doesn't include "
                                                     "browser notifications (they're part of Pro)")
    public_key: Optional[str] = Field(default=None, description="VAPID application server key (base64url); "
                                                                 "only when enabled and allowed")


# ---- custom scans (POST /v1/scans) --------------------------------------------------------------
class ScanProgress(BaseModel):
    phase: Literal["queued", "starting", "loading_universe", "scanning", "finishing", "complete", "failed"]
    symbols: Optional[int] = Field(default=None, description="Stocks being scanned (after the liquidity pre-filter)")
    elapsed_s: Optional[float] = None


class ScanParams(BaseModel):
    """The parameters the scan actually used (after plan rules)."""
    universe: Literal["sp500", "nasdaq", "combo", "us_market", "watchlist", "ticker", "earnings"]
    ticker: Optional[str] = None
    watchlist_id: Optional[int] = None
    earnings_window: Optional[Literal["today", "tomorrow", "week"]] = None
    score_all: bool = False
    profile: Literal["regular", "aggressive", "conservative"]
    session_requested: Literal["regular", "premarket", "afterhours"]
    session: Literal["regular", "premarket", "afterhours"] = Field(
        description="Session scanned: pre-market / after-hours outside that session scan the regular session")
    min_rsi: Optional[float] = None
    max_rsi: Optional[float] = None
    rebound: Optional[bool] = None
    momentum_recovery: Optional[bool] = None
    uptrend_pullback: Optional[bool] = None
    macd_confirmation: Optional[Literal["bullish_cross", "above_signal"]] = None
    min_price: float
    max_price: float
    min_dollar_vol: float
    min_gap: float
    apply_gap_filter: bool
    unusual_volume: bool
    top_n: int
    max_results: int = Field(description="This plan's row cap (Starter 25, Pro 100, Premium 200)")
    full_lists: bool = Field(description="True for Premium/admin: NASDAQ and Combo scan the full lists")
    max_nasdaq: Optional[int] = None
    max_combo: Optional[int] = None


class ScanResult(BaseModel):
    label: str
    session: str
    symbols_scanned: int
    duration_s: float
    total: int = Field(description="Setups found (at most top_n)")
    setups: List[ScanSetup] = []


class ScanJob(BaseModel):
    scan_id: str
    status: Literal["queued", "running", "complete", "failed"]
    universe: str
    params: ScanParams
    progress: Optional[ScanProgress] = None
    result: Optional[ScanResult] = Field(default=None, description="Present when status is complete")
    error: Optional[str] = Field(default=None, description="Present when status is failed; safe to show. \"Cancelled.\" after DELETE /v1/scans/{scan_id}")
    created_at: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None


class ScheduledScan(BaseModel):
    id: str
    name: str
    run_at: Literal["open", "midday", "close"] = Field(
        description="open 08:05-09:25 ET, midday 12:00-13:30 ET, close 16:20-18:00 ET, on trading days")
    request: Dict[str, Any] = Field(description="The custom scan request (same body as POST /v1/scans)")
    created_at: Optional[str] = None
    last_status: Optional[str] = Field(default=None, description="running, sent, unsubscribed, unverified, "
                                       "email_failed, failed or paused; null before the first run")
    last_detail: Optional[str] = None
    last_run_at: Optional[str] = None
    last_scan_id: Optional[str] = Field(default=None, description="The last run's scan (GET /v1/scans/{scan_id}, kept 7 days)")


# ---- scan history & historical research (P1-67, Pro) --------------------------------------------
class RunSummary(BaseModel):
    id: int
    name: Optional[str] = None
    label: Optional[str] = Field(default=None, description="SP500, NASDAQ, Combo, US Market, Watchlist (…), Search: X, 3-Step | …")
    row_count: Optional[int] = None
    duration_s: Optional[float] = None
    is_snapshot: bool = False
    created_at: Optional[str] = None


class RunDetail(RunSummary):
    total: int
    max_results: int
    limited: bool
    setups: List[ScanSetup] = []


class TrackRecordSummary(BaseModel):
    ranking: Literal["breakout", "prebreakout"]
    ranking_label: str
    horizon_days: int
    avg_excess_return: Optional[float] = Field(default=None, description="Mean return vs SPY (0.012 = +1.2%)")
    median_excess_return: Optional[float] = None
    win_rate: Optional[float] = Field(default=None, description="Deprecated alias for benchmark_outperformance_rate; strict >0 excess, ties count false")
    sample_size: Optional[int] = None
    runs_used: Optional[int] = None
    top_n: Optional[int] = None
    benchmark: str = "SPY"
    computed_at: Optional[str] = None
    sufficient: bool = Field(description="False while sample_size < min_sample_size (show 'still building')")

    methodology: str
    entry_policy: str
    avg_absolute_return: Optional[float] = None
    median_absolute_return: Optional[float] = None
    positive_return_rate: Optional[float] = Field(default=None, description="Share with absolute return >0; zero counts false")
    benchmark_outperformance_rate: Optional[float] = None
    observation_count: int = 0
    selected_count: int = 0
    evaluated_count: int = 0
    excluded_count: int = 0
    coverage_pct: Optional[float] = None
    exclusions: Dict[str, int] = {}
    unique_ticker_count: int = 0
    selected_unique_ticker_count: int = 0
    signal_date_count: int = 0
    snapshots_considered: int = 0
    ranking_unavailable_snapshots: int = 0
    observations: List[Dict[str, Any]] = []


class TrackRecord(BaseModel):
    disclaimer: str
    methodology: str
    min_sample_size: int
    summary: Dict[str, Any] = Field(default={}, description="UI headline: best horizon, sample readiness and plain-language read")
    summaries: List[TrackRecordSummary] = []


class TrackRecordDay(BaseModel):
    day: str
    methodology: str
    avg_excess_return: Optional[float] = None


class EarningsItem(BaseModel):
    ticker: str
    earnings_date: Optional[str] = Field(default=None, description="YYYY-MM-DD")
    days_until: Optional[int] = None
    time: Optional[str] = Field(default=None, description="bmo / amc / … when known")


class EarningsWeekName(BaseModel):
    ticker: str
    time: Optional[str] = Field(default=None, description="bmo (before the open), amc (after the close) or null")
    last: Optional[float] = None
    chg_pct: Optional[float] = None
    dollar_volume: Optional[float] = Field(default=None, description="Last close x volume; the day's sort order")
    score: Optional[float] = Field(default=None, description="HSF Score when this plan can see one")
    score_source: Optional[str] = Field(default=None, description="scan or auto (Premium auto-score)")
    on_watchlist: bool = False
    logo_url: str
    logo: Optional[Literal["standard", "light", "none"]] = Field(
        default=None, description="standard: show on a light chip; light: a white logo, show on a dark chip; "
                                  "none: no usable logo (show the letter); null: not checked")


class EarningsWeekDay(BaseModel):
    date: str = Field(description="YYYY-MM-DD (a trading day)")
    total: int = Field(description="Every company reporting that day, including ones not shown")
    shown: int
    names: List[EarningsWeekName]


class EarningsWeek(BaseModel):
    start: str
    end: str
    scan_at: Optional[str] = None
    per_day: int
    days: List[EarningsWeekDay]


class BriefIndex(BaseModel):
    label: str
    last: Optional[float] = None
    chg_pct: Optional[float] = None


class BriefMover(BaseModel):
    ticker: str
    chg_pct: Optional[float] = None


class BriefGapper(BaseModel):
    ticker: str
    last: Optional[float] = None
    chg_pct: Optional[float] = None
    gap_pct: Optional[float] = None
    earnings_days: Optional[int] = Field(default=None, description="Earnings in N days, when imminent")


class BriefPick(BaseModel):
    ticker: str
    prob: Optional[float] = None
    earnings_days: Optional[int] = None


class Brief(BaseModel):
    freshness: Optional[DataFreshness] = None
    available: bool = Field(description="False until the day's first scan snapshot exists")
    snapshot_time: Optional[str] = None
    phase: Optional[str] = Field(default=None, description="premarket / regular / afterhours / closed")
    market: List[BriefIndex] = []
    breadth: Optional[Dict[str, int]] = Field(default=None, description="{advancers, decliners} in the snapshot")
    sectors: List[Dict[str, Any]] = Field(default=[], description="[{sector, chg_pct}] best first")
    opportunities: List[Dict[str, Any]] = Field(default=[], description="Top opportunities with movement since the "
                                                "previous snapshot (same objects as the web's Market Brief)")
    has_previous_snapshot: bool = False
    gappers: List[BriefGapper] = []
    gainers: List[BriefMover] = []
    losers: List[BriefMover] = []
    golden_crosses: List[str] = []
    top_breakout_scores: List[Dict[str, Any]] = Field(default=[], description="[{ticker, score}]")
    prebreakout_picks: List[BriefPick] = Field(default=[], description="Premium; empty below Premium")
    prebreakout_locked: bool = False
    earnings_today: List[str] = []


class DayTraderRow(BaseModel):
    ticker: str
    open: Optional[float] = None
    last: Optional[float] = None
    change_dollar: Optional[float] = None
    chg_pct: Optional[float] = None
    vs_spy_pct: Optional[float] = Field(default=None, description=(
        "Today's Chg % minus SPY's at the same moment, percentage points; null without a SPY quote"))
    gap_pct: Optional[float] = None
    vwap: Optional[float] = None
    vs_vwap_pct: Optional[float] = None
    rvol: Optional[float] = None
    volume: Optional[float] = None
    adx: Optional[float] = Field(default=None, description="ADX (14, daily): trend strength 0-100; above 25 = strong trend")
    adr: Optional[float] = Field(default=None, description=(
        "ADR, 14-day average daily range in dollars: mean(High - Low) over the last 14 completed sessions"))
    day_range: Optional[float] = Field(default=None, description=(
        "DR: today's range in dollars (High - Low); null pre-market, when today's bar hasn't started"))
    dr_vs_adr: Optional[float] = Field(default=None, description=(
        "DR / ADR: above 1 means today has already moved more than the 14-day average"))
    supertrend: Optional[float] = None
    supertrend_direction: Optional[Any] = None
    ewo: Optional[float] = None
    previous_close: Optional[float] = None
    close_today: Optional[float] = Field(default=None, description="Regular-session close (today's bar)")
    session_chg_pct: Optional[float] = Field(default=None, description="After hours / closed: regular-session "
                                             "change (close vs previous close)")
    ext_chg_pct: Optional[float] = Field(default=None, description="After hours / closed: last trade vs the close")
    day_trade_score: Optional[float] = Field(default=None, description="DT score 0-100: setup strength and signal "
                                             "agreement (null with too little evidence). Off hours it scores the "
                                             "completed session.")
    dt_quality: Literal["strong", "developing", "weak", "insufficient"] = "insufficient"
    dt_direction: Literal["bullish", "bearish", "neutral"] = "neutral"
    dt_reasons: List[str] = Field(default=[], description="Signals behind the score")
    dt_conflicts: List[str] = Field(default=[], description="Signals that lower the score")
    quote_flags: List[str] = Field(default=[], description="Why the quote may be wrong: Extreme move, Far from "
                                   "VWAP, Stale quote. Flagged rows rank last.")
    traded_today: Optional[bool] = Field(default=None, description="Pre-market only: false until the name trades "
                                         "today; such rows have no change and no DT score")
    prior_session_chg_pct: Optional[float] = Field(default=None, description="Pre-market only: yesterday's "
                                                   "regular-session change (close vs the close before it)")
    prior_ah_chg_pct: Optional[float] = Field(default=None, description="Pre-market only, before today's first "
                                              "trade: last night's after-hours move (latest trade vs yesterday's close)")
    earnings_date: Optional[str] = Field(default=None, description="Next earnings date (ISO) when it is today "
                                         "through 3 days out (ET)")
    earnings_time: Optional[Literal["bmo", "amc"]] = Field(default=None, description="bmo = before the open, "
                                                           "amc = after the close")
    earnings_days: Optional[int] = Field(default=None, description="Calendar days until earnings (0 = today)")

    model_config = {"extra": "allow"}   # extra live fields (EMA cross, ranges, data source) pass through


class PremarketGapper(BaseModel):
    ticker: str
    last: float = Field(description="Today's latest pre-market trade")
    previous_close: float = Field(description="Yesterday's regular-session close")
    pct: float = Field(description="Pre-market move in percent vs the previous close")
    pm_volume: Optional[int] = Field(default=None, description="Shares traded since 4:00 ET on this feed")
    pm_dollar_volume: Optional[float] = None
    pm_vwap: Optional[float] = None
    pm_high: Optional[float] = None
    pm_low: Optional[float] = None
    trade_ts: Optional[str] = Field(default=None, description="Time of the latest trade")


class PremarketGappers(BaseModel):
    """Whole-market pre-market gappers (Pro). `active` is false outside pre-market
    (4:00 ET to the open), with no rows."""
    active: bool
    as_of: str
    feed: str = Field(description="Market data feed: iex (partial pre-market volume) or sip")
    rows: List[PremarketGapper] = []

class MovingNowRow(BaseModel):
    ticker: str
    spotted_at: str = Field(description="When HSF first spotted the stock today (ISO time)")
    spotted_price: Optional[float] = Field(default=None, description="Price when first spotted")
    spotted_chg_pct: Optional[float] = Field(default=None, description="Chg % vs yesterday's close when first spotted")
    last: Optional[float] = Field(default=None, description="Latest price; null when no live quote")
    chg_pct: Optional[float] = Field(default=None, description="Today's Chg % vs yesterday's close now")
    since_spotted_pct: Optional[float] = Field(default=None, description="Move since first spotted, percent")
    volume_pace: Optional[float] = Field(default=None, description=(
        "Today's volume vs the 20-day average daily volume for the share of the session gone (2.0 = twice usual)"))
    adr: Optional[float] = Field(default=None, description="14-day average daily range in dollars: mean(High - Low)")
    adr_used_pct: Optional[float] = Field(default=None, description=(
        "ADR used: today's range (High - Low) as a percent of the 14-day ADR now. Under 80 = room to move, "
        "80-100 = near a full day's range, over 100 = an unusually wide day"))
    spotted_adr_used_pct: Optional[float] = Field(default=None, description="ADR used when first spotted, percent")


class MovingNow(BaseModel):
    """Day Trader "Moving now" (Pro): stocks spotted as an intraday move starts today, with
    when and where they were first spotted. `active` is true while new stocks can be spotted
    (regular session from 9:40 AM ET); after that the day's list stays until the next session.
    Descriptive only; no proven multi-day edge, and it never feeds the HSF Score."""
    active: bool
    state: Literal["premarket", "open", "afterhours", "closed"]
    as_of: str
    session_date: str = Field(description="ET date the list belongs to")
    spotted_count: int = Field(description="Stocks spotted so far today (rows holds the top ones)")
    rule: str
    rows: List[MovingNowRow] = []


class DayTrader(BaseModel):
    state: Literal["premarket", "open", "afterhours", "closed"]
    source: str
    symbols: List[str]
    missing: int = Field(description="Symbols with no live quote")
    as_of: str
    summary: Dict[str, Any] = Field(default={}, description="UI summary counts: strong, developing, flagged, missing, best long/short")
    spy_chg_pct: Optional[float] = Field(default=None, description="SPY's Chg % in the same snapshot; null when unavailable")
    rows: List[DayTraderRow] = []


class PreviewExample(BaseModel):
    ticker: str
    detail: str = Field(description='Short line, e.g. "+6.2% · 3.4x volume"')


class FeaturePreview(BaseModel):
    kind: Literal["day_trader", "gappers", "earnings"]
    count: int = Field(description="How many names the full feature shows right now")
    state: Optional[str] = Field(default=None, description="Market session for live previews (premarket, open, closed...)")
    example: Optional[PreviewExample] = Field(default=None, description="The single top name; null when there is none")
    as_of: str


class DayTraderSparklines(BaseModel):
    checked: List[str]
    series: Dict[str, List[float]] = Field(default={}, description="Latest-session 1-minute closes, oldest first")


class DailyBarClose(BaseModel):
    close: float
    session: str = Field(description="Provider daily-bar session date; the session may still be in progress")


class Sparklines(BaseModel):
    last_bar: Dict[str, DailyBarClose] = Field(default={}, description="Latest finite daily-bar value and its source session; omitted when undated. Not a live quote.")
    series: Dict[str, List[float]] = Field(default={}, description="Ticker -> up to 21 daily closes, oldest first; the last is the session in progress during market hours. Tickers without bars are left out")


class LatestQuote(BaseModel):
    last: float = Field(description="Latest trade price (the day's close after the session ends)")
    prev_close: Optional[float] = Field(default=None, description="The close the change is measured from")
    chg_pct: Optional[float] = Field(default=None, description="Percent vs prev_close")
    gap_pct: Optional[float] = Field(default=None, description="Today's open vs prev_close (null before the open)")
    at: Optional[str] = Field(default=None, description="Time of that trade (ISO, UTC); for source daily_bar, the bar's session start")
    source: Literal["trade", "daily_bar"] = Field(default="trade", description="trade: the latest trade. daily_bar: no trade was returned, so `last` is that session's daily-bar close")


class LatestQuotes(BaseModel):
    """Latest trades from the quote provider, shared for about a minute. Tickers without a quote are left out."""
    quotes: Dict[str, LatestQuote] = {}
    feed: Optional[str] = Field(default=None, description="Provider feed: 'iex' (one exchange) or 'sip' (all exchanges)")


class ChatDestination(BaseModel):
    available: bool = Field(description="Set up on the server and switched on")
    connected: bool
    label: Optional[str] = Field(default=None, description="Chat or channel name; never the webhook URL")
    last_status: Optional[str] = Field(default=None, description="accepted or failed, for the latest alert")
    last_at: Optional[str] = None


class ChatAlerts(BaseModel):
    telegram: ChatDestination
    discord: ChatDestination
    plan_allows: bool = Field(default=False, description="The plan includes chat alerts (Pro and above)")


class TelegramLink(BaseModel):
    url: str = Field(description="https://t.me/<bot>?start=<one-time code>")
    expires_in_minutes: int


class NewsItem(BaseModel):
    id: str = ""
    headline: str
    summary: Optional[str] = None
    source: Optional[str] = Field(default=None, description="e.g. benzinga")
    author: Optional[str] = None
    url: Optional[str] = Field(default=None, description="The story on the publisher's site (http/https only)")
    published_at: str = Field(description="ISO, UTC")
    symbols: List[str] = []


class StockNews(BaseModel):
    """Alpaca News (Benzinga feed) for one ticker."""
    ticker: str
    items: List[NewsItem] = []
    available: bool = Field(description="False when news is switched off or the provider can't be reached")


class NewsFlag(BaseModel):
    count: int = Field(description="Stories in the window")
    latest_at: str = Field(description="Newest story (ISO, UTC)")
    headline: str = Field(description="Newest headline")


class NewsFlags(BaseModel):
    flags: Dict[str, NewsFlag] = Field(default={}, description="Only tickers with news are listed")
    hours: int = Field(description="Look-back window in hours")


class InsiderTrade(BaseModel):
    insider: str
    role: str = Field(description="Officer title, Director, 10% owner or Insider")
    type: Literal["Buy", "Sale"] = Field(description="Open-market purchase (P) or sale (S)")
    date: Optional[str] = None
    shares: Optional[float] = None
    price: Optional[float] = None
    value: Optional[float] = Field(default=None, description="shares x price, USD")
    url: Optional[str] = Field(default=None, description="The filing on sec.gov")


class FilingEvent(BaseModel):
    date: str
    form: str = "8-K"
    items: List[str] = Field(default=[], description="8-K item numbers, e.g. 2.02")
    labels: List[str] = Field(default=[], description="Plain names for the items")
    url: str


class InsiderSummary(BaseModel):
    buys: int
    sales: int
    buy_value: float
    sale_value: float
    days: int


class StockFilings(BaseModel):
    """SEC EDGAR filings for one ticker over the last 90 days."""
    ticker: str
    available: bool
    insider: List[InsiderTrade] = []
    events: List[FilingEvent] = []
    insider_summary: InsiderSummary


class ScorePoint(BaseModel):
    time: Optional[str] = Field(default=None, description="The full-market scan (ISO)")
    score: Optional[int] = Field(default=None, description="HSF Score in that scan, as the Scanner shows it; null when not ranked")
    signals: List[str] = []
    signals_added: List[str] = Field(default=[], description="Signals new since the scan before")


class ScoreHistory(BaseModel):
    ticker: str
    points: List[ScorePoint] = Field(default=[], description="Recent full-market scans, oldest first")


class StairSteppers(BaseModel):
    checked: List[str]
    matches: List[Dict[str, Any]] = Field(default=[], description="Symbols that pass the filters (r2, trend, pullback…)")
    all: List[Dict[str, Any]] = []


class AIText(BaseModel):
    run_id: Optional[int] = Field(default=None, description="The scan the text is about")
    ticker: Optional[str] = None
    snapshot_time: Optional[str] = None
    text: Optional[str] = Field(default=None, description="Markdown; null when there is nothing to explain")
    auto: bool = Field(default=False, description="Already written (by a Premium automation or an earlier request); no AI call was made")
    written_at: Optional[str] = Field(default=None, description="When a saved answer was written (UTC)")


class AIChatAnswer(BaseModel):
    run_id: Optional[int] = None
    answer: Optional[str] = None


class AIJournalCoach(BaseModel):
    closed: int = Field(description="Closed trades in the journal")
    min_trades: int = Field(description="Closed trades needed before coaching")
    text: Optional[str] = Field(default=None, description="Markdown bullets; null below min_trades")
    auto: bool = Field(default=False, description="A saved note (from the Friday email or an earlier request)")
    written_at: Optional[str] = Field(default=None, description="When the saved note was written (UTC)")


class AIScanView(BaseModel):
    name: str = "AI scan"
    universe: Literal["sp500", "nasdaq", "combo", "us_market", "watchlist", "ticker", "earnings"] = "sp500"
    ticker: str = ""
    watchlist_id: Optional[int] = None
    earnings_window: Literal["today", "tomorrow", "week"] = "today"
    session: Literal["regular", "premarket", "afterhours"] = "regular"
    top_n: Literal[10, 25, 50, 100, 200] = 25
    min_price: Optional[float] = None
    max_price: Optional[float] = None
    min_dollar_vol: Optional[float] = None
    unusual: bool = False
    gap: bool = False
    min_gap: Optional[float] = None
    min_rsi: Optional[float] = Field(None, ge=0, le=100)
    max_rsi: Optional[float] = Field(None, ge=0, le=100)
    rebound: Optional[bool] = None
    momentum_recovery: Optional[bool] = None
    uptrend_pullback: Optional[bool] = None
    macd_confirmation: Optional[Literal["bullish_cross", "above_signal"]] = None
    score_all: bool = False


class AIScanBuilder(BaseModel):
    view: AIScanView = Field(description="Custom scan settings in the saved-view shape (nothing runs)")
    explanation: Optional[str] = None


class JournalTrade(BaseModel):
    id: int
    ticker: str
    entry_price: Optional[float] = None
    shares: Optional[int] = None
    source: Optional[str] = Field(default=None, description="scan, paper or api")
    entered_at: Optional[str] = None
    exit_price: Optional[float] = None
    closed_at: Optional[str] = None
    open: bool
    mark: Optional[float] = Field(default=None, description="Live price for open trades, exit price for closed")
    pnl: Optional[float] = None
    pnl_pct: Optional[float] = None
    auto_alerts: Optional[Dict[str, float]] = Field(
        default=None, description="Premium: the stop and target price alerts HSF added for this open trade")
    stop_price: Optional[float] = Field(default=None, description="The stop you set (or the plan's, for paper fills)")
    stop: Optional[float] = Field(default=None, description="Open trades: the stop used for open risk (yours, else HSF's auto stop)")
    stop_source: Optional[Literal["yours", "auto"]] = None
    at_risk: Optional[float] = Field(default=None, description="Open trades: dollars lost if the stop hits, from the live price")


class Journal(BaseModel):
    limit: int = 200
    offset: int = 0
    has_more: bool = False
    trades: List[JournalTrade] = []
    stats: Optional[Dict[str, Any]] = Field(default=None, description="{closed, wins, avg_return_pct}; null before any closed trade")
    summary: Dict[str, Any] = Field(default={}, description="Page open/closed counts and P/L; win rate and average return use all closed trades")


class JournalGroup(BaseModel):
    label: str
    count: int
    wins: int
    win_rate: float
    avg_return_pct: float
    pnl: float


class JournalPick(BaseModel):
    ticker: Optional[str] = None
    return_pct: float


class JournalInsightSummary(BaseModel):
    wins: int
    losses: int
    win_rate: float
    avg_return_pct: float
    avg_win_pct: Optional[float] = None
    avg_loss_pct: Optional[float] = None
    profit_factor: Optional[float] = Field(default=None, description="Gross $ won / gross $ lost; null with no losses")
    total_pnl: float
    avg_hold_days: Optional[float] = None
    best: JournalPick
    worst: JournalPick


class JournalCurvePoint(BaseModel):
    closed_at: Optional[str] = None
    ticker: Optional[str] = None
    pnl: float
    cumulative_pnl: float


class JournalInsights(BaseModel):
    closed: int
    summary: Optional[JournalInsightSummary] = None
    curve: List[JournalCurvePoint] = []
    by_score: List[JournalGroup] = Field(default=[], description="By HSF Score when the trade was logged")
    by_hold: List[JournalGroup] = []
    by_source: List[JournalGroup] = []


class TradePlanLiquidity(BaseModel):
    dollar_volume_20d: Optional[float] = Field(default=None, description="Average daily dollar volume over 20 sessions, from the scan")
    spread_pct: Optional[float] = Field(default=None, description="Live ask minus bid as % of the mid price; null without a quote")
    position_value: float = Field(description="Shares x entry")
    position_pct_of_volume: Optional[float] = Field(default=None, description="Position value as % of the 20-day average dollar volume")


class TradePlanStopRule(BaseModel):
    source: Literal["setup", "volatility"] = Field(description="setup: where the named setup is proven wrong; volatility: half the 20-day volatility")
    setup: Optional[str] = Field(default=None, description="Named setup id the stop comes from")
    setup_name: Optional[str] = None
    level: Optional[float] = Field(default=None, description="The setup's level (20-day high cleared, 10-day average, today's open or 10-day low)")
    rule: str = Field(description="Plain-language stop rule")
    setup_stop_pct: Optional[float] = Field(default=None, description="The setup stop's distance before the 2-8% clamp, %")


class TradePlanDips(BaseModel):
    id: str
    name: str
    matured: int
    dip_median: Optional[float] = None
    dip_4_rate: Optional[float] = None
    dip_8_rate: Optional[float] = None
    winner_dip_p80: Optional[float] = None


class TradePlan(BaseModel):
    ticker: str
    entry: float
    entry_source: Literal["live", "scan"] = Field(default="scan", description="live: the latest trade (the scan's levels are recalculated from it); scan: the scan price")
    scan_price: Optional[float] = Field(default=None, description="The price when the scan ran")
    live_price: Optional[float] = None
    live_at: Optional[str] = Field(default=None, description="Time of the live trade")
    stop: float
    stop_pct: float
    targets: List[float]
    target_r: List[float]
    risk_per_share: float
    shares: int
    risk_budget: float
    shares_by_risk: Optional[int] = Field(default=None, description="Shares the risk budget alone allows")
    capped_by_position: Optional[bool] = Field(default=None, description="True when max_position_pct cut the share count")
    max_position_pct: Optional[float] = None
    position_pct_of_account: Optional[float] = Field(default=None, description="Shares x entry as % of the account")
    risk_if_stopped: Optional[float] = Field(default=None, description="Dollars lost if the stop hits: shares x risk per share")
    stop_rule: Optional[TradePlanStopRule] = None
    adr: Optional[float] = Field(default=None, description="Average daily range (high minus low) over 14 completed sessions, $")
    stop_adr: Optional[float] = Field(default=None, description="Risk per share in ADRs; under 1 = inside a normal day's swing")
    setup_dips: Optional[TradePlanDips] = Field(default=None, description="How past picks of the stop's setup moved against entry (setup record)")
    trigger: Optional[float] = Field(default=None, description="Breakout level: the 20-day high when the scan has it, else null")
    chase_limit: Optional[float] = Field(default=None, description="Don't-chase price: scan price + half the planned risk per share")
    moved_since_scan_pct: Optional[float] = Field(default=None, description="Live price vs scan price, %")
    liquidity: Optional[TradePlanLiquidity] = None
    warnings: List[str] = Field(default=[], description="Plain-language execution warnings: chasing, thin trading, wide spread, large position vs volume")


class PaperStatus(BaseModel):
    connected: bool
    connected_at: Optional[str] = None
    account: Optional[Dict[str, Any]] = Field(default=None, description="{status, buying_power, cash} from Alpaca; keys are never returned")


class PaperActivity(BaseModel):
    connected: bool
    positions: List[Dict[str, Any]] = []
    positions_available: bool = True
    orders: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = Field(default={}, description="UI summary: position/order counts, market value and unrealized P/L when available")


class PaperOrder(BaseModel):
    journal_synced: bool = Field(default=False, description="True only after an actual fill has been imported; pending fills retry on journal/activity refresh")
    order_id: Optional[str] = None
    status: str
    ticker: str
    qty: int
    filled_avg_price: Optional[Any] = None


class PaperOrderTracking(PaperOrder):
    state: Literal["pending", "submitted", "synced", "rejected"]
    filled_qty: float = 0
    broker_available: Optional[bool] = Field(default=None, description="False when this check could not reach or confirm the broker; saved status is retained")
    updated_at: Optional[str] = Field(default=None, description="Last saved tracking change; not a market quote timestamp")


class PlanTier(BaseModel):
    id: Literal["basic", "pro", "premium"]
    name: str
    price: str = Field(description='Display price, e.g. "$25/mo" or "Free"')
    yearly_price: Optional[str] = None
    tagline: str
    alert_limit: int
    highlights: List[str] = Field(description="What this plan adds over the one below it")


class PlanRow(BaseModel):
    label: str
    basic: Any = Field(description="true/false, or the alert limit for the alerts row")
    pro: Any
    premium: Any


class Plans(BaseModel):
    tiers: List[PlanTier]
    rows: List[PlanRow] = Field(description="The comparison table, derived from the real entitlement map")
    trial_days: int = Field(default=0, description="Days of free Pro a new account gets when it confirms its email (0 = none)")


class UnsubscribeState(BaseModel):
    email: str = Field(description="Masked, e.g. sa***@gmail.com")
    prefs: EmailPrefs


# --- Outcome Intelligence (/v1/outcomes/*) -----------------------------------------
# Returns are fractions (0.012 = +1.2%). Every aggregate carries its own counts; rates
# use the count named beside them. Nothing is zero-filled: missing data is null.

class OutcomeFilters(BaseModel):
    """The filters that produced this answer. All null/false = the complete dataset."""
    ticker: Optional[str] = None
    setup: Optional[str] = None
    signal: Optional[str] = None
    min_score: Optional[float] = None
    max_score: Optional[float] = None
    score_bucket: Optional[str] = None
    score_version: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    certified_only: bool = False
    matured_only: bool = False


class OutcomeInterval(BaseModel):
    low: float
    high: float


class OutcomeDateRange(BaseModel):
    start: Optional[str] = None
    end: Optional[str] = None


class OutcomeDataset(BaseModel):
    rows_loaded: int
    truncated: bool = Field(description="True when the row cap was hit (then the answer is not the full history)")
    loaded_at: str
    stale: bool = Field(description="True when the database could not be reached and the last good dataset was used")
    source: str


class OutcomeMetrics(BaseModel):
    horizon: int = Field(description="Trading days (1, 3 or 5)")
    sample_size: int = Field(description="Records in the group, any maturity")
    matured_count: int
    pending_count: int
    unavailable_count: int = Field(description="Outcome computed but no price was available; excluded")
    invalid_count: int = Field(description="Outcome timestamp at/before the observation; excluded")
    distinct_days: int = Field(description="Distinct entry days among matured records (observations on one day are correlated)")
    evidence_quality: Literal["INSUFFICIENT", "LIMITED", "MODERATE", "STRONG"]
    average_return: Optional[float] = None
    median_return: Optional[float] = None
    average_return_ci95: Optional[OutcomeInterval] = Field(default=None, description="Normal approximation; from 30 matured; assumes independence")
    win_count: int
    win_rate: Optional[float] = Field(default=None, description="Share of matured with return > 0")
    win_rate_ci95: Optional[OutcomeInterval] = Field(default=None, description="Wilson interval; assumes independence")
    benchmark_count: int = Field(description="Matured records with a benchmark return")
    average_benchmark_return: Optional[float] = None
    median_benchmark_return: Optional[float] = None
    average_excess_return: Optional[float] = None
    median_excess_return: Optional[float] = None
    benchmark_beat_count: int
    benchmark_beat_rate: Optional[float] = Field(default=None, description="Share of benchmark_count with excess > 0")
    benchmark_beat_rate_ci95: Optional[OutcomeInterval] = None
    mfe_count: int
    average_mfe: Optional[float] = None
    median_mfe: Optional[float] = None
    mae_count: int
    average_mae: Optional[float] = None
    median_mae: Optional[float] = None


class OutcomeCoverage(BaseModel):
    matured: int
    missing_benchmark: int
    benchmark_coverage: Optional[float] = None
    mfe_mae_available_for_horizon: bool
    missing_mfe_mae: int
    mfe_mae_coverage: Optional[float] = None


class _OutcomeEnvelope(BaseModel):
    filters: OutcomeFilters
    unit: Literal["signal_day", "observation"] = Field(
        description="signal_day = one record per ticker per entry day (the day's first observation); observation = every frozen row")
    horizon: Optional[int] = None
    raw_observations: int = Field(description="Frozen rows matching the filters before collapsing to the unit")
    date_range: OutcomeDateRange
    score_versions: Dict[str, int]
    warnings: List[str] = []
    evidence_thresholds: Dict[str, int] = Field(description="Minimum matured count per evidence label")
    disclaimer: str
    dataset: OutcomeDataset
    generated_at: str


class OutcomeSummary(_OutcomeEnvelope):
    total_observations: int
    matured_observations: int
    pending_observations: int
    unavailable_observations: int
    certified_observations: int
    metrics: OutcomeMetrics
    coverage: OutcomeCoverage


class OutcomeBucket(OutcomeMetrics):
    bucket: str
    min_score: int
    max_score: int
    same_day_count: int = Field(0, description="Matured signals that had same-day peers (days with one signal are left out)")
    median_same_day_excess: Optional[float] = Field(
        None, description="Median of (excess return minus the median excess of all signals that entered the same day)")
    top_day: Optional[str] = Field(None, description="Entry day holding more than 25% of this range's matured signals, if any")
    top_day_share: Optional[float] = Field(None, description="Share of this range's matured signals from its busiest entry day")


class OutcomeInversion(BaseModel):
    lower_bucket: str
    higher_bucket: str
    lower_value: float
    higher_value: float
    gap_ci95: Optional[OutcomeInterval] = Field(None, description="Day-clustered 95% interval of lower minus higher (median excess only)")
    holds_across_days: Optional[bool] = Field(
        None, description="True when the gap stays above zero when whole days are resampled (median excess only)")


class OutcomeMonotonicity(BaseModel):
    buckets_compared: List[str]
    monotonic: Optional[bool] = Field(default=None, description="null when fewer than two buckets have enough evidence")
    inversions: List[OutcomeInversion] = []
    confirmed_inversions: Optional[int] = Field(None, description="Inversions that hold across days (median excess only)")


class OutcomeCalibration(BaseModel):
    min_matured_per_bucket: int
    metrics: Dict[str, OutcomeMonotonicity]


class OutcomeScores(_OutcomeEnvelope):
    buckets: List[OutcomeBucket]
    unbucketed_count: int
    calibration: OutcomeCalibration


class OutcomeHorizonRow(OutcomeMetrics):
    coverage: OutcomeCoverage


class OutcomeHorizons(_OutcomeEnvelope):
    horizons: List[OutcomeHorizonRow]


class OutcomeScoreDistribution(BaseModel):
    scored: int
    unscored: int
    min: Optional[float] = None
    max: Optional[float] = None
    median: Optional[float] = None
    bucket_counts: Dict[str, int]


class OutcomeGroup(OutcomeMetrics):
    name: str
    score_distribution: OutcomeScoreDistribution
    supported_horizons: List[int]


class OutcomeGroups(_OutcomeEnvelope):
    group_by: Literal["setup", "signal", "condition"]
    groups_overlap: bool = Field(description="True for signals: one record can carry several")
    groups: List[OutcomeGroup]


class OutcomePoint(BaseModel):
    period_start: str
    observation_count: int
    matured_count: int
    pending_count: int
    evidence_quality: str
    average_return: Optional[float] = None
    median_return: Optional[float] = None
    average_excess_return: Optional[float] = None
    median_excess_return: Optional[float] = None
    win_rate: Optional[float] = None
    benchmark_beat_rate: Optional[float] = None
    benchmark_count: int


class OutcomeTimeseries(_OutcomeEnvelope):
    period: Literal["day", "week", "month"]
    points: List[OutcomePoint]


class OutcomeHorizonResult(BaseModel):
    horizon: int
    status: Literal["pending", "matured", "unavailable", "invalid"]
    raw_return: Optional[float] = None
    benchmark_return: Optional[float] = None
    excess_return: Optional[float] = None
    mfe: Optional[float] = None
    mae: Optional[float] = None


class OutcomeObservation(BaseModel):
    observation_id: Optional[str] = None
    ticker: str
    observed_at: Optional[str] = None
    entry_day: Optional[str] = None
    hsf_score: Optional[float] = Field(default=None, description="As frozen at signal time")
    score_bucket: Optional[str] = None
    score_version: Optional[str] = None
    setup: Optional[str] = None
    signals: List[str] = []
    status: Optional[str] = None
    prebreakout_prob: Optional[float] = None
    certified: bool
    benchmark_symbol: Optional[str] = None
    entry_price: Optional[float] = Field(default=None, description="Not stored by the outcome engine yet (always null)")
    outcome_price: Optional[float] = Field(default=None, description="Not stored by the outcome engine yet (always null)")
    observations_that_day: Optional[int] = Field(default=None, description="Frozen rows for this ticker on this entry day (they share one outcome)")
    outcomes: List[OutcomeHorizonResult]


class OutcomePage(BaseModel):
    page: int
    page_size: int
    total: int
    items: List[OutcomeObservation]


class OutcomeQuery(_OutcomeEnvelope):
    metrics: OutcomeMetrics
    coverage: OutcomeCoverage
    observations: OutcomePage


class OutcomeSymbol(_OutcomeEnvelope):
    ticker: str
    horizons: List[OutcomeMetrics]
    observations: OutcomePage


# ---- admin console (admins only) ----------------------------------------------------------------
class AdminUser(BaseModel):
    username: str
    full_name: Optional[str] = None
    tier: str
    is_active: bool
    is_admin: bool
    email_verified: bool
    created_at: Optional[str] = None


class AdminUsers(BaseModel):
    users: List[AdminUser]


class AdminCreateUser(BaseModel):
    email: str = Field(max_length=254)
    full_name: str = Field(max_length=120)
    password: str = Field(max_length=200)
    tier: Literal["basic", "pro", "premium"] = "basic"
    active: bool = True


class AdminUserTarget(BaseModel):
    username: str = Field(max_length=254)


class AdminUpdateUser(AdminUserTarget):
    tier: Optional[Literal["basic", "pro", "premium"]] = None
    is_active: Optional[bool] = None


class AdminSetRole(AdminUserTarget):
    is_admin: bool


class AdminChangeEmail(AdminUserTarget):
    new_email: str = Field(max_length=254)
    keep_verified: bool = False


class AdminChangeEmailPreview(BaseModel):
    old_email: str
    new_email: str
    move: Dict[str, int] = Field(description="Rows per table that move to the new address")
    clear: Dict[str, int] = Field(description="Sessions and one-time links per table that are deleted")
    problems: List[str] = Field(description="Reasons the change can't go ahead yet")
    stripe_customer: bool
    email_verified: bool


class AdminAuditEvent(BaseModel):
    at: Optional[str] = None
    actor: Optional[str] = None
    action: str
    target: Optional[str] = None
    details: str


class AdminAudit(BaseModel):
    events: List[AdminAuditEvent]


class AdminSubsystem(BaseModel):
    name: str
    status: Optional[str] = None
    label: Optional[str] = None
    reason: Optional[str] = None


class AdminIncident(BaseModel):
    severity: Optional[str] = None
    id: Optional[str] = None
    age_hours: Optional[float] = None
    summary: Optional[str] = None
    recommended_action: Optional[str] = None


class AdminEmailJob(BaseModel):
    job: str
    label: Optional[str] = None
    status: Optional[str] = None
    detail: Optional[str] = None


class AdminEmailHealth(BaseModel):
    status: str
    day: Optional[str] = None
    jobs: List[AdminEmailJob]


class AdminHealth(BaseModel):
    operations: Dict[str, Any] = Field(description="Operations summary: freshness, last runs")
    health_score: Optional[float] = None
    human_action: Optional[str] = None
    next_expected_scan: Optional[str] = None
    subsystems: List[AdminSubsystem]
    incidents: List[AdminIncident]
    email: Optional[AdminEmailHealth] = None


class AdminCheck(BaseModel):
    name: str
    status: Literal["ok", "warn", "error", "not_configured"]
    detail: Optional[str] = None
    ms: Optional[float] = None


class AdminEarningsCache(BaseModel):
    last_refresh: Optional[str] = None
    dated_rows: Optional[int] = None


class AdminProviders(BaseModel):
    checked_at: str
    checks: List[AdminCheck]
    earnings_cache: AdminEarningsCache


class AdminScanError(BaseModel):
    at: Optional[str] = None
    context: Optional[str] = None
    username: Optional[str] = None
    tickers: Optional[int] = None
    error_type: Optional[str] = None
    message: str


class AdminLoginAttempt(BaseModel):
    at: Optional[str] = None
    username: Optional[str] = None
    success: bool
    ip_address: Optional[str] = None


class AdminAiUsage(BaseModel):
    feature: str
    calls: int


class AdminActivity(BaseModel):
    scan_errors: List[AdminScanError]
    login_attempts: List[AdminLoginAttempt]
    ai_usage: List[AdminAiUsage]


class AdminDbCheck(BaseModel):
    connected: bool
    earnings_rows: Optional[int] = None
    bad_symbols: Optional[int] = None
    issues: List[str]


class AdminEarningsRefresh(BaseModel):
    state: Literal["idle", "running", "done", "failed"]
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    started_by: Optional[str] = None
    symbols: Optional[int] = None
    dated: Optional[int] = None
    error: Optional[str] = None


# ---- admin analytics (Phase 2) -------------------------------------------------------------------
class AdminOverview(BaseModel):
    total_users: int
    active_users_30d: int
    new_users_7d: int
    scans_today: int
    paying_users: int


class AdminSystemStatus(BaseModel):
    system: str
    status: str
    reason: str


class AdminUsersDay(BaseModel):
    day: str
    new: int
    total: int


class AdminScansDay(BaseModel):
    day: str
    scheduled: int
    user: int


class AdminPlanCount(BaseModel):
    plan: str
    users: int


class AdminConversions(BaseModel):
    signups: int
    paid: int
    signup_to_paid: Optional[float] = Field(None, description="Fraction of recorded signups with a recorded paid conversion")
    destinations: List[AdminPlanCount] = []


class AdminRecoveryEvent(BaseModel):
    started_at: Optional[str] = None
    incident: Optional[str] = None
    action: Optional[str] = None
    result: Optional[str] = None


class AdminFunnelStep(BaseModel):
    key: str
    label: str
    users: int
    of_signups: Optional[float] = Field(None, description="Fraction of the period's sign-ups that reached this step")


class AdminFunnelSource(BaseModel):
    source: str
    signed_up: int
    verified: int
    engaged: int
    paid: int


class AdminFunnel(BaseModel):
    steps: List[AdminFunnelStep]
    by_source: List[AdminFunnelSource] = []
    invite_trials: int = Field(0, description="Accounts in the period with a free Pro trial from an invite")
    unavailable: List[str] = Field([], description="Steps that failed to load and count as zero")


class AdminAnalytics(BaseModel):
    loaded_at: Optional[str] = None
    days: int
    unavailable: List[str] = Field([], description="Sources that failed to load; the rest is still shown")
    overview: AdminOverview
    systems: List[AdminSystemStatus]
    users_daily: List[AdminUsersDay]
    plans: List[AdminPlanCount]
    scans_daily: List[AdminScansDay]
    conversions: AdminConversions
    recovery: List[AdminRecoveryEvent]
    funnel: Optional[AdminFunnel] = Field(None, description="Sign-up funnel for accounts created in the period")


class AdminPerfGroup(BaseModel):
    key: Optional[str] = None
    column: Optional[str] = None
    n: int
    matured: int
    sufficient: bool
    positive_rate: Optional[float] = None
    average_return: Optional[float] = None
    median_return: Optional[float] = None
    average_mfe: Optional[float] = None
    average_mae: Optional[float] = None


class AdminSignalOptions(BaseModel):
    signals: List[str]
    cohorts: List[str]
    horizons: List[str]
    sessions: List[str]
    score_low: Optional[int] = None
    score_high: Optional[int] = None


class AdminSignalSummary(BaseModel):
    observations: int
    matured: int
    n: int
    sufficient: bool
    positive_rate: Optional[float] = None
    average_return: Optional[float] = None
    median_return: Optional[float] = None
    average_mfe: Optional[float] = None
    average_mae: Optional[float] = None


class AdminSignals(BaseModel):
    """Returns are fractions. Missing outcomes are excluded, never counted as zero."""
    loaded_at: Optional[str] = None
    days: int
    min_n: int
    loaded_observations: int = Field(0, description="Observations read for this period (newest first)")
    truncated: bool = Field(False, description="The period holds more observations than were read")
    options: AdminSignalOptions
    summary: AdminSignalSummary
    by_signal_horizon: List[AdminPerfGroup]
    score_available: bool
    score_horizon: Optional[str] = None
    score_buckets: List[AdminPerfGroup]
    score_matrix: List[AdminPerfGroup]


class AdminFunnelStage(BaseModel):
    stage: str
    count: int
    pct: Optional[float] = None


class AdminCohort(BaseModel):
    cohort: str
    observations: int


class AdminEvidenceReadiness(BaseModel):
    state: str
    reason: Optional[str] = None
    trading_days: Optional[Any] = None
    trading_days_preferred: Optional[Any] = None
    scan_runs: Optional[Any] = None
    scan_runs_preferred: Optional[Any] = None
    formal_evaluation: Optional[str] = None
    completed_evaluation_run: Optional[int] = None


class AdminEvidence(BaseModel):
    loaded_at: Optional[str] = None
    days: int
    loaded_observations: int = 0
    truncated: bool = False
    funnel: List[AdminFunnelStage]
    pending: int
    excluded: int
    metadata_completeness: Optional[float] = None
    oldest_pending: Optional[str] = None
    latest_observation: Optional[str] = None
    latest_matured: Optional[str] = None
    last_maturation_run: Optional[str] = None
    cohorts: List[AdminCohort]
    readiness: AdminEvidenceReadiness


class AdminStairWindow(BaseModel):
    window: Optional[Any] = None
    horizon: str
    observations: Optional[int] = None
    matured: int
    positive_rate: Optional[float] = None
    average_return: Optional[float] = None
    median_return: Optional[float] = None
    mfe: Optional[float] = None
    mae: Optional[float] = None


class AdminStairStepper(BaseModel):
    loaded_at: Optional[str] = None
    days: int
    observations: int
    latest: Optional[str] = None
    horizons: List[str]
    windows: List[AdminStairWindow]
    best_window: Optional[Any] = None
    verdict_reason: Optional[str] = None


class AdminMlGate(BaseModel):
    gate: str
    kind: str
    value: Optional[Any] = None
    needs: str
    status: str
    progress: float = Field(..., description="0 to 1")
    why: Optional[str] = None


class MlCaptureHealth(BaseModel):
    gate: str
    window_start: str
    window_trading_days: int
    total: int
    captured: int
    missing: int
    last_failure_at: Optional[str] = None
    healthy_since: Optional[str] = None
    healthy_rows: int
    current_window_trading_days: int
    current_total: int
    current_captured: int
    failure_reasons: Dict[str, int]


class AdminMlReadiness(BaseModel):
    status: str
    recommendation: str
    generated_at: Optional[str] = None
    matured_signal_days: int
    matured_rows: int
    matured_trading_days: int
    matured_symbols: int
    outcome_coverage_recent: Optional[float] = None
    walk_forward_folds: int
    gates: List[AdminMlGate]
    capture_health: List[MlCaptureHealth] = Field(default_factory=list)
    blocking_reasons: List[str]
    estimate_trading_days: Optional[int] = None


# ---- getting started, unread alerts, feedback, shared stock links (api.web_state, api.share) ----
class GettingStartedStep(BaseModel):
    id: Literal["watchlist", "alert", "delivery", "guide"]
    title: str
    detail: str
    href: str = Field(description="Where the step is done in the web app")
    done: bool


class GettingStarted(BaseModel):
    show: bool = Field(description="False once every step is done or the card was closed")
    dismissed: bool
    done: int
    total: int
    steps: List[GettingStartedStep]


class UnreadAlerts(BaseModel):
    count: int = Field(description="Alerts fired since the Alerts page was last opened (at most 99)")
    seen_at: Optional[str] = None


class FeedbackItem(BaseModel):
    id: int
    user_id: str
    kind: str
    message: str
    path: Optional[str] = None
    plan: Optional[str] = None
    build: Optional[str] = None
    created_at: str
    founder: bool = Field(default=False, description="Sent by a founding member (listed first until answered)")
    answered_at: Optional[str] = None
    answered_by: Optional[str] = None


class FeedbackAnswered(BaseModel):
    answered: bool = True


class FounderFeedbackStatus(BaseModel):
    count: int = Field(description="Founder messages not yet marked answered")
    oldest: Optional[str] = None
    reply_target: Optional[str] = Field(default=None, description="HSF_FOUNDER_REPLY_TARGET, shown to founders when set")


class PublicTopSetup(BaseModel):
    ticker: str
    hsf_score: Optional[int] = None
    setup: Optional[str] = None
    change_pct: Optional[float] = None


class PublicTopSetups(BaseModel):
    scan_at: Optional[str] = None
    stale: bool = Field(default=False, description="The latest scan is older than expected")
    setups: List[PublicTopSetup] = Field(description="Top three ranked setups (HSF Score 40 or more)")
    ranked_total: int = Field(description="Ranked setups in the latest scan")
    free_rows: int = Field(description="How many of them a free Starter account sees in the Scanner")


class BrokerLink(BaseModel):
    ticker: str
    exchange: Optional[str] = Field(default=None, description="Listing exchange code from the market-data provider (NASDAQ, NYSE, ARCA, ...)")
    url: str = Field(description="Where the button opens: the stock's Webull quote page, or Webull's markets page when the exchange is unknown")
    exact: bool = Field(description="True when url is the stock's own Webull page")


class PublicStock(BaseModel):
    ticker: str
    name: Optional[str] = None
    price: Optional[float] = None
    change_pct: Optional[float] = None
    scan_at: Optional[str] = None
    ranked: bool = Field(description="In the latest scan's ranked setups (HSF Score 40 or more)")
    hsf_score: Optional[int] = None
    setup: Optional[str] = None
    reason: Optional[str] = Field(default=None, description="The first reason only; the rest needs an account")
    hidden_insights: int = Field(description="Other reasons, signals and risks shown after signing up")


# ---- marketing: email list, public weekly recap, admin report ----------------------------------
class ListSubscribe(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    attribution: Dict[str, str] = Field(default_factory=dict, max_length=12,
                                        description="utm_* tags and referrer from the visitor's first page")
    surface: Optional[str] = Field(default=None, max_length=40, description="Which page the form was on")
    website: Optional[str] = Field(default=None, max_length=200, description="Leave empty (a trap for bots)")


class WaitlistJoin(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    product: Literal["tollguard"] = Field(description="Which product's waitlist")
    surface: Optional[str] = Field(default=None, max_length=40, description="Which page the form was on")
    website: Optional[str] = Field(default=None, max_length=200, description="Leave empty (a trap for bots)")


class ListSubscribeResult(BaseModel):
    ok: bool = True
    message: str


class ListStatus(BaseModel):
    email: str = Field(description="Masked address")
    status: Literal["pending", "confirmed", "unsubscribed"]


class ListAction(BaseModel):
    token: str = Field(min_length=10, max_length=64)
    action: Literal["confirm", "unsubscribe"]


class ListConfig(BaseModel):
    enabled: bool


class RecapName(BaseModel):
    ticker: str
    name: Optional[str] = None
    days: int = Field(description="Trading days the name was in the first scan's top 10")
    best_score: int
    setup: Optional[str] = None
    first_day: str


class RecapEarningsName(BaseModel):
    ticker: str
    time: Optional[str] = None


class RecapEarningsDay(BaseModel):
    date: str
    total: int
    names: List[RecapEarningsName] = []


class RecapEarnings(BaseModel):
    start: str
    end: str
    days: List[RecapEarningsDay] = []


class RecapPickResult(BaseModel):
    ticker: str
    day: str
    score: int
    return_5d: float = Field(description="Fraction, close to close over 5 trading days")
    spy_5d: Optional[float] = None
    excess_5d: Optional[float] = None


class RecapLastWeek(BaseModel):
    start: str
    end: str
    picks: int = Field(description="Matured daily top picks that week")
    pending: int
    avg_return: Optional[float] = None
    avg_spy: Optional[float] = None
    avg_excess: Optional[float] = None
    beat_rate: Optional[float] = None
    up_rate: Optional[float] = None
    best: List[RecapPickResult] = []
    worst: List[RecapPickResult] = []


class PublicRecap(BaseModel):
    week: str
    start: str
    end: str
    built_at: str
    scan_days: int
    ranked_names: int
    ranked: List[RecapName] = []
    last_week: Optional[RecapLastWeek] = Field(default=None, description="How the week before's daily top picks did over 5 trading days vs SPY")
    earnings: Optional[RecapEarnings] = None


class MarketCondition(BaseModel):
    available: bool
    condition: Optional[Literal["trending_up", "choppy", "risk_off"]] = None
    label: Optional[str] = None
    advice: Optional[str] = Field(default=None, description="What the condition means for setups, in plain words")
    why: Optional[str] = Field(default=None, description="The numbers behind it, in one sentence")
    as_of: Optional[str] = Field(default=None, description="SPY daily bar the condition is based on")
    spy_close: Optional[float] = None
    spy_vs_sma20_pct: Optional[float] = None
    spy_vs_sma50_pct: Optional[float] = None
    sma20_rising: Optional[bool] = None
    volatility_20d_pct: Optional[float] = None
    rule: str


class RecordInterval(BaseModel):
    low: float
    high: float


class RecordSummary(BaseModel):
    picks: int = Field(description="Matured picks")
    days: int
    pending: int = Field(description="Picks still inside their 5 trading days")
    unavailable: int = Field(description="Matured but no price was available; excluded")
    first_day: Optional[str] = None
    last_day: Optional[str] = None
    avg_return: Optional[float] = None
    median_return: Optional[float] = None
    avg_spy: Optional[float] = None
    avg_excess: Optional[float] = None
    median_excess: Optional[float] = None
    beat_rate: Optional[float] = None
    up_rate: Optional[float] = None
    excess_ci95: Optional[RecordInterval] = Field(default=None, description="Day-clustered bootstrap interval of avg_excess")


class RecordCondition(BaseModel):
    condition: Literal["trending_up", "choppy", "risk_off"]
    label: str
    picks: int
    days: int
    avg_return: Optional[float] = None
    avg_excess: Optional[float] = None
    median_excess: Optional[float] = None
    beat_rate: Optional[float] = None


class RecordPick(BaseModel):
    ticker: str
    day: str
    score: int
    setup: Optional[str] = None
    status: str
    return_5d: Optional[float] = None
    spy_5d: Optional[float] = None
    excess_5d: Optional[float] = None
    condition: Optional[str] = None


class PublicRecord(BaseModel):
    horizon_days: int
    top_per_day: int
    min_score: int
    summary: RecordSummary
    verdict: Literal["ahead", "behind", "no_edge_yet"]
    verdict_text: str
    min_days: int
    by_condition: List[RecordCondition] = []
    recent: List[RecordPick] = Field(default=[], description="Newest matured picks first")
    generated_at: str


class RecapWeek(BaseModel):
    week: str
    start: str
    end: str


class PublicRecapIndex(BaseModel):
    latest: Optional[PublicRecap] = None
    weeks: List[RecapWeek] = []


class MarketingSourceRow(BaseModel):
    source: str
    visits: int
    clicks: int
    list_signups: int
    list_confirmed: int
    accounts: int
    paid: int
    founders: int


class MarketingTotals(BaseModel):
    visits: int = 0
    clicks: int = 0
    list_signups: int = 0
    list_confirmed: int = 0
    accounts: int = 0
    paid: int = 0
    founders: int = 0


class MarketingCampaign(BaseModel):
    utm_source: str
    campaign: str
    visits: int
    clicks: int
    list_signups: int
    accounts: int


class MarketingList(BaseModel):
    confirmed: int
    pending: int
    unsubscribed: int
    new_in_period: int
    sync_configured: bool = Field(description="Confirmed addresses are copied to a Resend segment")


class AdminMarketing(BaseModel):
    days: int
    by_source: List[MarketingSourceRow] = []
    totals: MarketingTotals
    campaigns: List[MarketingCampaign] = []
    founder_revenue_cents: int = 0
    list: MarketingList
    unavailable: List[str] = []


class SocialPreview(BaseModel):
    kind: str
    week: str
    post_at: str
    image_url: str
    texts: Dict[str, str] = Field(description="Post text per network (threads, linkedin, instagram)")
    problem: Optional[str] = Field(None, description="Why it would be refused (a performance claim), if so")


class SocialPostStatus(BaseModel):
    kind: str
    week: str
    post_at: str
    preview: Optional[SocialPreview] = None
    drafted: int = 0
    failed: int = 0


class SocialChannel(BaseModel):
    name: str
    service: str


class SocialDraftRow(BaseModel):
    kind: str
    week: str
    service: Optional[str] = None
    channel_name: Optional[str] = None
    status: str
    error: Optional[str] = None
    attempts: int = 0
    updated_at: str


class AdminSocial(BaseModel):
    configured: bool = Field(description="BUFFER_API_KEY is set on the API")
    enabled: bool
    channels: List[SocialChannel] = []
    channel_error: Optional[str] = None
    posts: List[SocialPostStatus] = []
    recent: List[SocialDraftRow] = []


class SocialSendResult(BaseModel):
    sent: int = 0
    already: int = 0
    failed: int = 0
    gave_up: int = 0
    skipped: Optional[str] = None
    why: Optional[str] = None
    error: Optional[str] = None


class PublicSocialPost(BaseModel):
    kind: str
    week: str
    image: Dict[str, Any] = Field(description="What the post's image shows (kind-specific)")
