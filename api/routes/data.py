"""Scans and stocks, watchlists, price alerts and alert rules."""
from __future__ import annotations

import datetime as dt
import json
import logging
from typing import Any, Dict, List, Literal, Optional

from fastapi import Depends, FastAPI, HTTPException, Path, Query
from pydantic import BaseModel, Field

from api import models, user_data
from api.deps import (
    _AUTH,
    _OWNED,
    TICKER,
    _aware,
    _capabilities,
    _rule_errors,
    _user,
    current_account,
    entitlements_for,
)
from api.scans import json_safe

log = logging.getLogger("hsf_api")



class WatchlistCreate(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    make_default: bool = False


class WatchlistUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=80)
    make_default: bool = Field(default=False, description="true makes this the default watchlist")
    pinned: Optional[bool] = Field(default=None, description="Pin (true) or unpin (false) the list")
    archived: Optional[bool] = Field(default=None, description="Archive (true) or bring back (false); the default list can't be archived")


class TickersCopyBody(BaseModel):
    to_watchlist_id: int
    tickers: List[str] = Field(min_length=1, max_length=user_data.MAX_TICKERS_PER_REQUEST)
    move: bool = Field(default=False, description="true removes them from this list after copying")


class WatchlistMergeBody(BaseModel):
    from_watchlist_id: int = Field(description="The list to fold into this one; it is deleted afterwards")


class TickersBody(BaseModel):
    tickers: List[str] = Field(min_length=1, max_length=user_data.MAX_TICKERS_PER_REQUEST)


class NoteBody(BaseModel):
    note: Optional[str] = Field(default=None, max_length=user_data.MAX_NOTE_LEN)


class AlertCreate(BaseModel):
    type: str = Field(description="breakout, watchlist, price, move, rvol, trigger, ema_cross or ewo_cross")
    ticker: Optional[str] = Field(default=None, max_length=12)
    threshold: Optional[float] = None
    direction: Optional[str] = Field(default=None, max_length=12)
    watchlist_only: bool = False


class AlertRuleCreate(BaseModel):
    rule_type: str = Field(description="See GET /v1/alerts/rules/types, e.g. HSF_SCORE_CROSS_ABOVE")
    ticker: Optional[str] = Field(default=None, max_length=12, description="One ticker, or set watchlist_id")
    watchlist_id: Optional[int] = Field(default=None, ge=1, description="Every symbol on this watchlist")
    threshold: Optional[float] = None
    value: Optional[str] = Field(default=None, max_length=300, description=(
        "SETUP_APPEARED: only this setup (optional). SCAN_MATCH: JSON filters, any of "
        "name, setup, min_price, max_price, min_rvol"))
    delivery_channels: Optional[List[Literal["in_app", "email"]]] = Field(
        default=None, max_length=2, description="Default in_app; email is Pro+")
    cooldown_seconds: Optional[int] = Field(default=None, ge=0, le=7 * 86400,
                                            description="Default 1 day for level rules, 1 hour for transitions")
    enabled: bool = True


class AlertRuleUpdate(BaseModel):
    threshold: Optional[float] = None
    value: Optional[str] = Field(default=None, max_length=300)
    enabled: Optional[bool] = None
    delivery_channels: Optional[List[Literal["in_app", "email"]]] = Field(default=None, min_length=1, max_length=2)
    cooldown_seconds: Optional[int] = Field(default=None, ge=0, le=7 * 86400)


class AlertUpdate(BaseModel):
    enabled: bool


def _watched_tickers(user: str) -> set:
    """Every ticker on the user's watchlists, for row tags; empty when the lists can't be read."""
    try:
        from db import watchlists as wl

        out: set = set()
        for w in wl.list_watchlists(user)[:20]:
            out.update(wl.get_watchlist_tickers(int(w["id"]), user))
        return out
    except Exception:  # a tag is not worth failing the page
        log.warning("earnings scan: watchlists unavailable", exc_info=True)
        return set()


def register(app: FastAPI) -> None:
    # ---- step 5: scans and stock detail ----
    @app.get("/v1/today/me", response_model=models.TodayPersonal, responses=_AUTH, summary="Today: your sections")
    def today_personal(account: Dict[str, Any] = Depends(current_account),
                       seen: Optional[int] = Query(None, ge=1, description="Market run this browser last saw (from `marker`)"),
                       baseline: Optional[int] = Query(None, ge=1, description="Its baseline run (from `marker`)")) -> Dict[str, Any]:
        """New since your last visit and your watchlist against the latest market scan."""
        from api.today import build_personal

        return build_personal(_user(account), seen, baseline)

    @app.get("/v1/market/tape", response_model=models.Tape, responses=_AUTH, summary="Price strip")
    def market_tape(account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        """SPY, QQQ, IWM, DIA, AAPL, MSFT, NVDA and TSLA: last price and change vs the previous close."""
        from api.today import market_phase, tape_quotes

        try:
            phase = market_phase(dt.datetime.now(dt.timezone.utc))
        except Exception:
            phase = None
        return {"quotes": tape_quotes(), "phase": phase}

    @app.get("/v1/scans/latest", response_model=models.LatestScan, responses=_AUTH)
    def scans_latest(account: Dict[str, Any] = Depends(current_account),
                     limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0, le=10_000),
                     min_score: int = Query(0, ge=0, le=100),
                     signal: Optional[str] = Query(None, pattern="^(golden_cross|breakout|prebreakout|gapper|gainer)$",
                                                   description="Only setups with this signal"),
                     sort: Literal["score", "chg_pct", "gap_pct", "rvol", "prob", "rs_20d"] = Query(
                         "score", description="Order of the rows the plan sees (descending); the plan's rows are "
                                              "always its top HSF-ranked setups"),
                     min_price: Optional[float] = Query(None, ge=0, le=1_000_000, description="Last price at least this"),
                     max_price: Optional[float] = Query(None, ge=0, le=1_000_000, description="Last price at most this"),
                     min_rvol: Optional[float] = Query(None, ge=0, le=1000, description="Relative volume at least this (x)"),
                     sector: Optional[str] = Query(None, max_length=64, description="Only setups in this sector (see sectors)"),
                     beating_spy: bool = Query(False, description="Only setups up more than SPY over the last 20 sessions"),
                     stocks_only: bool = Query(False, description="Leave ETFs out (Today's Top setups and the starter watchlist do)"),
                     named_setup: Optional[str] = Query(
                         None, pattern="^(breakout|pullback|gap_and_go|coiled|golden_cross|oversold_bounce)$",
                         description="Only stocks matching this named rules-based setup (see /v1/setups)"),
                     cap: Optional[Literal["micro", "small", "mid", "large", "mega"]] = Query(
                         None, description="Only setups of this company size by market cap: micro <$300M, small "
                                           "$300M-2B, mid $2-10B, large $10-200B, mega $200B+")
                     ) -> Dict[str, Any]:
        """The latest market scan's HSF setups, ranked as in the Scanner, up to the plan's row cap."""
        from api.scans import latest_scan

        ent = entitlements_for(account)
        if signal == "prebreakout" and not ent["entitlements"].get("can_early_breakout"):
            raise HTTPException(403, "PreBreakout is a Premium feature.")
        return latest_scan(ent["entitlements"], ent["tier"], limit=limit, offset=offset,
                           min_score=min_score, signal=signal, sort=sort,
                           min_price=min_price, max_price=max_price, min_rvol=min_rvol, sector=sector,
                           size=cap, beating_spy=beating_spy, stocks_only=stocks_only, named_setup=named_setup)

    @app.get("/v1/scans/latest/earnings", response_model=models.EarningsScan,
             responses={**_AUTH, 403: {"description": "Pro feature"}}, summary="Earnings scanner")
    def scans_earnings(account: Dict[str, Any] = Depends(current_account),
                       window: Literal["today", "tomorrow", "week"] = Query(
                           "today", description="today (free), tomorrow or week = today + 7 days (Pro)"),
                       time: Optional[Literal["bmo", "amc"]] = Query(None, description="Before open or after close only"),
                       include_unranked: bool = Query(False, description="Also list names that report but did not rank")
                       ) -> Dict[str, Any]:
        """Setups in the latest market scan that report earnings in the window, soonest first,
        then by HSF Score, up to the plan's row cap."""
        from api.scans import earnings_scan

        ent = entitlements_for(account)
        if window != "today" and not ent["entitlements"].get("can_earnings"):
            raise HTTPException(403, "The earnings week ahead is a Pro feature.")
        user = _user(account)
        custom = None
        if include_unranked:
            try:   # scores from the user's earnings scan this past hour; none on any error
                from api.scan_jobs import latest_earnings_job

                custom = latest_earnings_job(user)
            except Exception:
                custom = None
        auto = None
        if include_unranked and ent["entitlements"].get("can_earnings_autoscore"):
            try:   # Premium: every reporter scored by the scheduled scan; none on any error
                from api.scans import earnings_autoscore

                auto = earnings_autoscore(ent["entitlements"])
            except Exception:
                auto = {"at": None, "rows": {}}
        return json_safe(earnings_scan(ent["entitlements"], ent["tier"], window=window, time=time,
                                       include_unranked=include_unranked, watched=_watched_tickers(user),
                                       custom=custom, auto=auto))

    @app.get("/v1/scans/latest/movers", response_model=models.ScoreMovers, responses=_AUTH,
             summary="Biggest HSF Score moves since the previous scan")
    def scans_movers(account: Dict[str, Any] = Depends(current_account),
                     limit: int = Query(5, ge=1, le=10)) -> Dict[str, Any]:
        """Setups ranked in both of the two latest full-market scans whose HSF Score rose or
        fell the most, within the plan's Scanner row cap."""
        from api.scans import score_movers

        return json_safe(score_movers(entitlements_for(account)["tier"], limit=limit))

    @app.get("/v1/sparklines", response_model=models.Sparklines, responses=_AUTH, summary="Daily sparklines")
    def sparklines(account: Dict[str, Any] = Depends(current_account),
                   symbols: str = Query(..., max_length=2000, description="Comma-separated; the first 50 are returned")
                   ) -> Dict[str, Any]:
        """Each ticker's last 21 daily closes, for the Scanner, Watchlists and Today row sparklines."""
        from api.scans import daily_closes

        return json_safe(daily_closes(symbols.split(",")))

    @app.get("/v1/quotes", response_model=models.LatestQuotes, responses=_AUTH, summary="Latest quotes")
    def quotes(account: Dict[str, Any] = Depends(current_account),
               symbols: str = Query(..., max_length=2000, description="Comma-separated; the first 50 are returned")
               ) -> Dict[str, Any]:
        """Each ticker's latest trade and change vs the previous close, for the Watchlists Refresh."""
        from api.scans import latest_quotes

        return json_safe(latest_quotes(symbols.split(",")))

    @app.get("/v1/stocks/{ticker}/score-history", response_model=models.ScoreHistory, responses=_AUTH)
    def stock_score_history(ticker: str = TICKER, account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        """The ticker's HSF Score in each recent full-market scan, with the Scanner's scores."""
        from api.scans import score_history

        return json_safe(score_history(ticker, entitlements_for(account)["entitlements"]))

    @app.get("/v1/stocks/{ticker}", response_model=models.StockDetail, responses=_AUTH)
    def stock(ticker: str = TICKER, account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        """Stock Intelligence for one ticker: score, signals, reasons and risks, lifecycle,
        daily bars, and your watchlists and alerts on it."""
        from api.scans import daily_bars, daily_indicator_evidence, stock_detail
        from api.today import volume_feed

        t = ticker.strip().upper()
        user = _user(account)
        out = stock_detail(t, entitlements_for(account)["entitlements"])
        try:
            bars = daily_bars(t)
        except Exception:  # chart data is optional; the page still renders
            bars = {"bars": [], "as_of": None}
        out["indicator_evidence"] = daily_indicator_evidence(bars["bars"])
        from api.sectors import company_facts

        out["company"] = company_facts(t)
        out.update({"bars": bars["bars"], "bars_as_of": bars["as_of"], "volume_feed": volume_feed(),
                    "watchlists": user_data.watchlists_with(user, t),
                    "alerts": json_safe(user_data.alerts_for(user, t))})
        return out

    @app.get("/v1/stocks/{ticker}/news", response_model=models.StockNews, responses=_AUTH, summary="Company news")
    def stock_news(ticker: str = TICKER, account: Dict[str, Any] = Depends(current_account),
                   limit: int = Query(10, ge=1, le=10)) -> Dict[str, Any]:
        """Recent headlines for the ticker from Alpaca News (Benzinga), newest first, from the
        last two weeks. Shared for 5 minutes. available=false when news is switched off or the
        provider can't be reached."""
        from api import news

        return news.stock_news(ticker, limit)

    @app.get("/v1/news/flags", response_model=models.NewsFlags, responses=_AUTH, summary="Which tickers have news today")
    def news_flags(account: Dict[str, Any] = Depends(current_account),
                   symbols: str = Query(..., max_length=2000, description="Comma-separated; the first 50 are checked")
                   ) -> Dict[str, Any]:
        """Tickers with a news story in the last 24 hours, for the Scanner's News marker."""
        from api import news

        return news.news_flags(symbols.split(","))

    @app.get("/v1/stocks/{ticker}/filings", response_model=models.StockFilings, responses=_AUTH,
             summary="SEC filings: insider trades and 8-K events")
    def stock_filings(ticker: str = TICKER, account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        """Open-market insider buys and sales (Form 4) and company events (8-K) from SEC EDGAR
        in the last 90 days. Shared for 3 hours. available=false when EDGAR can't be reached
        or filings are switched off."""
        from api import filings

        return filings.stock_filings(ticker)

    # ---- step 6: watchlists ----
    @app.get("/v1/watchlists", response_model=List[models.Watchlist], responses=_AUTH)
    def watchlists(account: Dict[str, Any] = Depends(current_account)) -> List[Dict[str, Any]]:
        return user_data.list_watchlists(_user(account))

    @app.post("/v1/watchlists", response_model=models.WatchlistDetail, status_code=201,
              responses={**_AUTH, 403: {"description": "Watchlist limit reached"},
                         409: {"description": "A watchlist with that name exists"}})
    def watchlist_create(body: WatchlistCreate, account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        return json_safe(user_data.create_watchlist(_user(account), body.name, body.make_default))

    @app.get("/v1/watchlists/{watchlist_id}", response_model=models.WatchlistDetail, responses=_OWNED)
    def watchlist_get(watchlist_id: int, account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        """The list with each ticker's row in the latest market scan (`items[].latest`)."""
        from api.scans import watchlist_scan_state

        out = user_data.get_watchlist(_user(account), watchlist_id)
        state = watchlist_scan_state([i["ticker"] for i in out["items"]], entitlements_for(account)["entitlements"])
        ent = entitlements_for(account)["entitlements"]
        out = {**out, "scan_at": state["scan_at"], "scan_total": state.get("total"), "stale": state["stale"],
               "items": [{**i, "latest": state["rows"].get(str(i["ticker"]).upper())} for i in out["items"]]}
        # Premium: unranked stocks get the scheduled scan's auto-score pass (items[].auto).
        if ent.get("can_watchlist_autoscore") and any(i["latest"] is None for i in out["items"]):
            try:
                from api.scans import _iso, _ticker_key, watchlist_autoscore

                auto = watchlist_autoscore(ent)
                # A new market scan can land before its auto-score pass finishes (or
                # after that pass fails). Don't mix the previous pass into this scan.
                scan_at = dt.datetime.fromisoformat(state["scan_at"]) if state["scan_at"] else None
                auto_at = _aware(auto.get("at"))
                if scan_at and (auto_at is None or auto_at < _aware(scan_at)):
                    auto = {"at": None, "rows": {}}
                out["items"] = [i if i["latest"] is not None else {**i, "auto": auto["rows"].get(_ticker_key(i["ticker"]))}
                                for i in out["items"]]
                out["auto_scored_at"] = _iso(auto["at"]) if any(i.get("auto") for i in out["items"]) else None
            except Exception as e:  # never fail the watchlist over the auto-score
                log.warning(json.dumps({"event": "watchlist_autoscore_failed", "error": type(e).__name__}))
        return json_safe(out)

    @app.patch("/v1/watchlists/{watchlist_id}", response_model=models.WatchlistDetail,
               responses={**_OWNED, 409: {"description": "A watchlist with that name exists"}})
    def watchlist_update(watchlist_id: int, body: WatchlistUpdate,
                         account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        return json_safe(user_data.update_watchlist(_user(account), watchlist_id, name=body.name,
                                                    make_default=body.make_default, pinned=body.pinned,
                                                    archived=body.archived))

    @app.post("/v1/watchlists/{watchlist_id}/merge", response_model=models.WatchlistMerged,
              responses={**_OWNED, 409: {"description": "Same list"}}, summary="Merge another list into this one")
    def watchlist_merge(watchlist_id: int, body: WatchlistMergeBody,
                        account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        """Copies the other list's tickers (with added date, price and note) that aren't here
        yet, then deletes it. Its list alerts are switched off, like a delete."""
        from api import alert_rules
        from db import alert_rules as rule_store

        user = _user(account)
        out = user_data.merge_watchlist(user, watchlist_id, body.from_watchlist_id)
        try:
            alert_rules._db(rule_store.disable_rules_for_watchlist, user, body.from_watchlist_id)
        except Exception as e:
            log.warning(json.dumps({"event": "watchlist_rules_disable_failed", "error": type(e).__name__}))
        return json_safe(out)

    @app.delete("/v1/watchlists/{watchlist_id}", status_code=204, responses=_OWNED)
    def watchlist_delete(watchlist_id: int, account: Dict[str, Any] = Depends(current_account)) -> None:
        """Alert rules on this watchlist are switched off (kept, so you can see why)."""
        from api import alert_rules
        from db import alert_rules as rule_store

        user_data.delete_watchlist(_user(account), watchlist_id)
        try:  # best effort: the evaluator skips rules whose watchlist is gone either way
            alert_rules._db(rule_store.disable_rules_for_watchlist, _user(account), watchlist_id)
        except Exception as e:
            log.warning(json.dumps({"event": "watchlist_rules_disable_failed", "error": type(e).__name__}))

    @app.get("/v1/watchlists/{watchlist_id}/intelligence", response_model=models.WatchlistIntelligence,
             responses=_OWNED, summary="HSF intelligence for every symbol on a watchlist")
    def watchlist_intelligence(watchlist_id: int, account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        """Score, rank and their change since the previous scan, setup, signals, PreBreakout
        (Premium), price, RVOL, EMA cross, freshness and active alert count for each symbol,
        from the latest saved market scan (no live quote calls). Fields with no canonical
        source are null and listed in `unavailable_fields`."""
        from api import watchlist_intel

        user = _user(account)
        wl = user_data.get_watchlist(user, watchlist_id)
        return json_safe(watchlist_intel.intelligence(user, wl, entitlements_for(account)["entitlements"]))

    @app.get("/v1/watchlists/{watchlist_id}/changes", response_model=models.WatchlistChanges,
             responses=_OWNED, summary="What changed on a watchlist since the previous scan")
    def watchlist_changes(watchlist_id: int, account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        """The canonical HSF changes (new, dropped, rising/falling, status, fading, signals
        incl. PreBreakout) between the two latest market scans for this list's symbols, with
        rank moves, plus your rule alerts on them since the previous scan."""
        from api import watchlist_intel

        user = _user(account)
        wl = user_data.get_watchlist(user, watchlist_id)
        return json_safe(watchlist_intel.changes(user, wl, entitlements_for(account)["entitlements"]))

    @app.get("/v1/watchlists/{watchlist_id}/performance", response_model=models.WatchlistPerformance,
             responses=_OWNED, summary="How each ticker did since you added it")
    def watchlist_performance(watchlist_id: int, account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        """Each symbol's move from the price when it was added (saved price, else the last daily
        close at that time) to the latest daily close, next to SPY over the same span. Best first."""
        from api import watchlist_perf

        wl = user_data.get_watchlist(_user(account), watchlist_id)
        return json_safe(watchlist_perf.performance(wl))

    @app.post("/v1/watchlists/{watchlist_id}/tickers", response_model=models.TickersResult, responses=_OWNED)
    def watchlist_add(watchlist_id: int, body: TickersBody,
                      account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        return user_data.add_tickers(_user(account), watchlist_id, body.tickers)

    @app.post("/v1/watchlists/{watchlist_id}/tickers/remove", response_model=models.TickersRemoved,
              responses=_OWNED, summary="Remove several tickers at once")
    def watchlist_remove_many(watchlist_id: int, body: TickersBody,
                              account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        return user_data.remove_tickers(_user(account), watchlist_id, body.tickers)

    @app.post("/v1/watchlists/{watchlist_id}/tickers/copy", response_model=models.TickersCopied,
              responses={**_OWNED, 409: {"description": "Same list"}}, summary="Copy or move tickers to another list")
    def watchlist_copy(watchlist_id: int, body: TickersCopyBody,
                       account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        return user_data.copy_tickers(_user(account), watchlist_id, body.to_watchlist_id, body.tickers, move=body.move)

    @app.delete("/v1/watchlists/{watchlist_id}/tickers/{ticker}", status_code=204, responses=_OWNED)
    def watchlist_remove(watchlist_id: int, ticker: str = TICKER,
                         account: Dict[str, Any] = Depends(current_account)) -> None:
        user_data.remove_ticker(_user(account), watchlist_id, ticker.upper())

    @app.patch("/v1/watchlists/{watchlist_id}/tickers/{ticker}", status_code=204, responses=_OWNED)
    def watchlist_note(watchlist_id: int, body: NoteBody, ticker: str = TICKER,
                       account: Dict[str, Any] = Depends(current_account)) -> None:
        user_data.set_note(_user(account), watchlist_id, ticker.upper(), body.note)

    # ---- step 6: alerts ----
    @app.get("/v1/alerts", response_model=models.Alerts, responses=_AUTH)
    def alerts(account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        ent = entitlements_for(account)
        items = user_data.list_alerts(_user(account))
        by_type: Dict[str, int] = {}
        for a in items:
            by_type[str(a.get("type") or "unknown")] = by_type.get(str(a.get("type") or "unknown"), 0) + 1
        active = sum(1 for a in items if a.get("enabled"))
        fired = sum(1 for a in items if a.get("last_fired_at"))
        return json_safe({"limit": ent["alert_limit"], "used": len(items),
                          "email_enabled": bool(ent["entitlements"].get("can_email_alerts")),
                          "summary": {"active": active, "paused": len(items) - active, "fired_recently": fired,
                                      "by_type": by_type,
                                      "delivery": {"in_app": True,
                                                   "email": bool(ent["entitlements"].get("can_email_alerts")),
                                                   "browser_push": bool(ent["entitlements"].get("can_email_alerts"))}},
                          "alerts": items})

    @app.post("/v1/alerts", response_model=models.Alert, status_code=201,
              responses={**_AUTH, 403: {"description": "Plan alert limit reached"},
                         409: {"description": "You already have this alert"},
                         422: {"description": "Invalid type, ticker, threshold or direction"}})
    def alert_create(body: AlertCreate, account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        """Same types and rules as the web app. Starter 1 alert, Pro 5, Premium 25."""
        ent = entitlements_for(account)
        try:
            created = user_data.create_alert(_user(account), ent["alert_limit"], body.type, ticker=body.ticker,
                                             threshold=body.threshold, direction=body.direction,
                                             watchlist_only=body.watchlist_only)
        except user_data.Conflict:
            raise
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        return json_safe(created)

    @app.patch("/v1/alerts/{alert_id}", response_model=models.Alert, responses=_OWNED)
    def alert_update(alert_id: int, body: AlertUpdate, account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        return json_safe(user_data.set_alert_enabled(_user(account), alert_id, body.enabled))

    @app.delete("/v1/alerts/{alert_id}", status_code=204, responses=_OWNED)
    def alert_delete(alert_id: int, account: Dict[str, Any] = Depends(current_account)) -> None:
        user_data.delete_alert(_user(account), alert_id)

    @app.get("/v1/alerts/types", response_model=List[models.AlertType], responses=_AUTH)
    def alert_types(account: Dict[str, Any] = Depends(current_account)) -> List[Dict[str, Any]]:
        """The alert types and their input rules (what POST /v1/alerts validates), for building forms."""
        return user_data.alert_types()

    @app.get("/v1/alerts/events", response_model=List[models.AlertEvent],
             responses={**_AUTH, 422: {"description": "Invalid cursor or filter"}})
    def alert_events(account: Dict[str, Any] = Depends(current_account),
                     limit: int = Query(20, ge=1, le=100),
                     ticker: Optional[str] = Query(None, pattern=r"^[A-Za-z0-9][A-Za-z0-9.\-]{0,9}$"),
                     rule_id: Optional[int] = Query(None, ge=1, description="Only this rule's events"),
                     watchlist_id: Optional[int] = Query(None, ge=1, description="Only rule events from this watchlist"),
                     triggered_after: Optional[dt.datetime] = Query(None),
                     triggered_before: Optional[dt.datetime] = Query(None),
                     source: Optional[Literal["alert", "rule"]] = Query(None, description="alert: ticker alerts; rule: alert rules"),
                     cursor: Optional[str] = Query(None, max_length=200, description="The last event's cursor, for the next page")
                     ) -> List[Dict[str, Any]]:
        """Your fired alerts (ticker alerts and alert rules), newest first. Page with `cursor`."""
        from api import alert_rules

        try:
            return json_safe(alert_rules.list_events(
                _user(account), limit=limit, ticker=ticker.upper() if ticker else None, rule_id=rule_id,
                watchlist_id=watchlist_id, triggered_after=_aware(triggered_after),
                triggered_before=_aware(triggered_before), cursor=cursor, source=source))
        except alert_rules.RuleError as e:
            raise HTTPException(422, str(e)) from e

    # ---- alert rules (server-evaluated conditions on HSF intelligence) ----
    @app.get("/v1/alerts/rules", response_model=models.AlertRules, responses=_AUTH, summary="Your alert rules")
    def alert_rules_list(account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        """Your alert rules, the plan's active-alert limit (shared with ticker alerts) and
        what the plan allows."""
        from api import alert_rules

        ent = entitlements_for(account)
        user = _user(account)
        return json_safe({"limit": ent["alert_limit"], "used": alert_rules.count_active(user),
                          "capabilities": _capabilities(ent), "rules": alert_rules.list_rules(user)})

    @app.get("/v1/alerts/rules/types", response_model=List[models.AlertRuleType], responses=_AUTH,
             summary="Alert rule types")
    def alert_rule_types(account: Dict[str, Any] = Depends(current_account)) -> List[Dict[str, Any]]:
        """The rule types, their thresholds and whether your plan includes each."""
        from api import alert_rules

        return alert_rules.rule_types(entitlements_for(account)["entitlements"])

    @app.post("/v1/alerts/rules", response_model=models.AlertRule, status_code=201, summary="Create an alert rule",
              responses={**_AUTH, 403: {"description": "Plan limit, rule type or channel not on your plan"},
                         404: {"description": "Watchlist not found (or not yours)"},
                         409: {"description": "You already have this rule"},
                         422: {"description": "Invalid rule"}})
    def alert_rule_create(body: AlertRuleCreate, account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        """Set exactly one of `ticker` or `watchlist_id` (neither for market-wide types such as
        SCAN_MATCH). Rules count toward the plan's alert limit together with ticker alerts."""
        from api import alert_rules

        with _rule_errors():
            return json_safe(alert_rules.create_rule(_user(account), entitlements_for(account), body.model_dump()))

    @app.get("/v1/alerts/rules/{rule_id}", response_model=models.AlertRule, responses=_OWNED, summary="One alert rule")
    def alert_rule_get(rule_id: int = Path(ge=1), account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        from api import alert_rules

        return json_safe(alert_rules.get_rule(_user(account), rule_id))

    @app.patch("/v1/alerts/rules/{rule_id}", response_model=models.AlertRule, summary="Change an alert rule",
               responses={**_OWNED, 403: {"description": "Plan limit or channel not on your plan"},
                          422: {"description": "Invalid change"}})
    def alert_rule_update(body: AlertRuleUpdate, rule_id: int = Path(ge=1),
                          account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        """Threshold, value, enabled, channels, cooldown. A new threshold or value starts the
        rule from a fresh baseline."""
        from api import alert_rules

        with _rule_errors():
            return json_safe(alert_rules.update_rule(_user(account), entitlements_for(account), rule_id,
                                                     body.model_dump(exclude_unset=True)))

    @app.delete("/v1/alerts/rules/{rule_id}", status_code=204, responses=_OWNED, summary="Delete an alert rule")
    def alert_rule_delete(rule_id: int = Path(ge=1), account: Dict[str, Any] = Depends(current_account)) -> None:
        """Its past events stay in /v1/alerts/events."""
        from api import alert_rules

        alert_rules.delete_rule(_user(account), rule_id)
