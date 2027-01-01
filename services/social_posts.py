"""Weekly social posts, written by HSF and sent to Buffer as drafts for an admin to approve.

Seven posts a week, each to every Buffer channel (Instagram, Threads, LinkedIn, ...):

    earnings   Mon 8:30am ET   the week's biggest reporters (api/earnings_week)
    spotlight  Tue noon ET     one of SPOTLIGHT_POSTS (a feature), in turn by week
    product    Wed noon ET     one of PRODUCT_POSTS, in turn by week
    explainer  Thu noon ET     one of EXPLAINER_POSTS (a term or idea), in turn by week
    record     Fri 9am ET      how every named setup did, two weeks back, losers included (compose_record)
    founding   Fri noon ET     Founding 100 seats left (skipped when closed or sold out)
    recap      Sat 10am ET     the top 3 from the public weekly recap (api/public_recap)

api/ops_jobs.py sends each one from the evening before (recap: from Saturday 1am ET, once
the week's recap is published) until 2 hours before its post time. Each channel gets its own text: a
link tagged with utm_source for that network (so visits show up in Admin > Marketing),
or "link in bio" plus hashtags on Instagram, where caption links don't work. Every post
carries an image drawn by the web app at /social/<kind>/<week>.png from the same stored
post (GET /v1/public/social/<kind>/<week>).

Drafts only: nothing publishes until someone approves it in Buffer. Text is checked for
performance claims (returns, wins, "beat", percentages) before anything is sent; the
forward test found no proven edge, so posts say what HSF ranked or shows, never how it did.
The one exception is the Friday record post: it reports results, so it may show numbers, but
only for every setup at once (best and worst stock of each), with RECORD_DISCLAIMER, and
never with promotional words (_RECORD_BANNED).

Env:
    BUFFER_API_KEY              personal key from publish.buffer.com/settings/api (none: nothing sent)
    HSF_SOCIAL_DRAFTS_ENABLED   0 stops the weekly sends (default on)
    HSF_SOCIAL_CHANNELS         optional comma list of Buffer services to use (default: every channel)
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode

log = logging.getLogger("hsf.social_posts")

UTC = dt.timezone.utc
BUFFER_API = "https://api.buffer.com"
KINDS = ("earnings", "spotlight", "product", "explainer", "record", "founding", "recap")
# kind -> (weekday, hour, minute) of the post, ET
POST_AT = {"earnings": (0, 8, 30), "spotlight": (1, 12, 0), "product": (2, 12, 0), "explainer": (3, 12, 0),
           "record": (4, 9, 0), "founding": (4, 12, 0), "recap": (5, 10, 0)}
# First week a kind is sent automatically (earlier weeks were written by hand in Buffer).
START_WEEK = {"spotlight": "2026-W48", "explainer": "2026-W47", "record": "2026-W53"}
# The record post covers setups flagged this many weeks before its own week: a pick's 5-day
# result is scored about 8 calendar days after it (db.setup_observations.list_pending).
RECORD_LAG_WEEKS = 2
RECORD_DISCLAIMER = "Past results, not a forecast."
THREADS_MAX = 500  # Threads rejects longer posts
# Picks still unscored this many days after their week (Thursday 6pm ET drafts come 13 days
# after) have no price bars, e.g. a stock that stopped trading, and are left out.
RECORD_SCORE_GRACE_DAYS = 12
MAX_ATTEMPTS = 3
PREVIEW_TTL_S = 600
LEAD = dt.timedelta(hours=2)  # automatic drafts stop this long before the post time
NAMES_PER_DAY = 3
UTM_SOURCE = {"threads": "threads", "linkedin": "linkedin", "instagram": "instagram", "twitter": "x", "x": "x",
              "bluesky": "bluesky", "facebook": "facebook", "mastodon": "mastodon"}
TOPIC = {"earnings": "Earnings"}
HASHTAGS = {"earnings": "#earnings #stocks #stockmarket #investing",
            "record": "#stocks #stockmarket #trading #tradingsetups"}
DEFAULT_HASHTAGS = "#stocks #stockmarket #investing #trading"

PRODUCT_POSTS = (
    {"headline": "The whole U.S. market, ranked.",
     "body": ("HSF scans thousands of U.S. stocks through the day and ranks the setups that stand out, "
              "each with an HSF Score from 0 to 100.\n\n"
              "The score shows how strongly the technical evidence lines up right now. It's not a prediction, "
              "it's a shortlist to start your research."),
     "points": ["Thousands of U.S. stocks, scanned all day", "An HSF Score from 0 to 100", "The reasons behind each score"],
     "cta": "Free to start, no card", "page": "/"},
    {"headline": "Every earnings report, one calendar.",
     "body": ("Every U.S. company reporting this week, biggest names first, with the time of each report "
              "(before the open or after the close) on one calendar."),
     "points": ["Biggest reporters first", "Before open or after close", "The whole week at a glance"],
     "cta": "This week's calendar", "page": "/weekly"},
    {"headline": "Know when a setup changes.",
     "body": ("Set an alert on a stock and HSF tells you when its setup changes, so you don't have to "
              "watch charts all day."),
     "points": ["Alerts on the stocks you follow", "Sent when the setup changes", "No chart-watching"],
     "cta": "Take a look", "page": "/"},
    {"headline": "Why a stock ranks, not just that it does.",
     "body": ("Every stock HSF ranks comes with the reasons behind its score and the risks to watch, "
              "in plain English."),
     "points": ["The reasons behind each score", "The risks to watch", "In plain English"],
     "cta": "See how HSF works", "page": "/how-hsf-works"},
)

# Tuesday: one feature at a time.
SPOTLIGHT_POSTS = (
    {"headline": "The day's movers, ranked live.",
     "body": ("Market hours move fast. HSF's Day Trader ranks the session's movers live, each with a DT score, "
              "relative volume and where it trades against VWAP.\n\n"
              "It also flags stair-steppers: stocks climbing or sliding in a tight, straight line on the 1-minute "
              "chart. It describes the path so far, not where it goes next."),
     "points": ["A DT score for every mover", "Relative volume and VWAP", "Stair-steppers, minute by minute"],
     "cta": "See it", "page": "/"},
    {"headline": "Gappers, before the bell.",
     "body": ("Before the open: which stocks are gapping?\n\n"
              "HSF lists the pre-market gappers across the whole U.S. market, with pre-market volume next to each "
              "one, so you start the day with a short list instead of a blank screen. Pre-market prints usually "
              "show up from about 8:00 AM ET."),
     "points": ["Every U.S. stock, before the open", "Pre-market volume for each", "From about 8:00 AM ET"],
     "cta": "Part of Pro", "page": "/pricing"},
    {"headline": "Ask your scan a question.",
     "body": ("A scan full of names and no time to read them all? Ask it.\n\n"
              "HSF's AI research answers plain-English questions about a scan: which setups have the most "
              "confirming signals, which names report earnings soon, what the top three have in common. It uses "
              "only that scan's data and never tells you to buy or sell."),
     "points": ["Plain-English questions", "Answers from that scan only", "Never says buy or sell"],
     "cta": "Part of Premium", "page": "/pricing"},
    {"headline": "Rankings, on the record.",
     "body": ("Hindsight makes every stock list look smart. So HSF keeps a public record instead.\n\n"
              "Every Saturday, the week's most-ranked setups are saved exactly as they were ranked, and never "
              "edited afterward."),
     "points": ["Saved every Saturday", "Never edited afterward", "Free to browse, no sign-up"],
     "cta": "Browse any week, no sign-up needed", "page": "/weekly"},
    {"headline": "Your watchlist, scored.",
     "body": ("Add the stocks you follow to a watchlist and see them in the Scanner next to their HSF Score.\n\n"
              "On Premium, watchlist stocks the scan didn't rank get scored too, so nothing you follow is left "
              "blank."),
     "points": ["Your stocks in the Scanner", "An HSF Score for each", "Unranked names scored on Premium"],
     "cta": "Start a watchlist", "page": "/"},
)

# Thursday: one term or idea, explained.
EXPLAINER_POSTS = (
    {"headline": "What's behind a score.",
     "body": ("A score on its own doesn't tell you much.\n\n"
              "Every stock HSF ranks shows why it's there: the setup it fits, how today's volume compares to "
              "normal, how it has traded over the last 20 sessions, and the risks to watch."),
     "points": ["The setup it fits", "Volume against normal", "The risks to watch"],
     "cta": "How the HSF Score works", "page": "/how-hsf-works"},
    {"headline": "Setups, sorted.",
     "body": ("Not every setup is the same idea. HSF tags each stock it ranks by setup:\n\n"
              "Breakout: pushing through a recent high\n"
              "Gapper: opening well away from yesterday's close\n"
              "Golden cross: 50-day average crossing above the 200-day\n"
              "Earnings: reporting soon"),
     "points": ["Breakout: a new recent high", "Gapper: away from the close", "Golden cross: 50-day over 200"],
     "cta": "Filter the scanner down to the one you trade", "page": "/"},
    {"headline": "What RVOL tells you.",
     "body": ("RVOL, or relative volume, compares a stock's volume today with its usual volume. An RVOL of 2 "
              "means about twice the usual.\n\n"
              "HSF shows it next to every stock it ranks, because a move on heavy volume reads differently from "
              "one on light volume."),
     "points": ["Today's volume vs its usual", "2 means about twice the usual", "On every ranked stock"],
     "cta": "How HSF works", "page": "/how-hsf-works"},
    {"headline": "Above or below VWAP?",
     "body": ("VWAP is the average price paid for a stock today, weighted by volume. Day traders watch whether "
              "a stock trades above or below it.\n\n"
              "HSF's Day Trader shows where each mover trades against VWAP, live through the session."),
     "points": ["Volume-weighted average price", "Starts fresh every session", "Live in Day Trader"],
     "cta": "See Day Trader", "page": "/"},
    {"headline": "What's a stair-stepper?",
     "body": ("A stair-stepper is a stock moving in a tight, straight line on the 1-minute chart.\n\n"
              "HSF measures it with R²: how closely the recent bars fit a straight line, where 1.0 is "
              "perfectly straight. It describes the path so far, not where it goes next."),
     "points": ["A tight line, minute by minute", "Measured with R²", "Describes, doesn't predict"],
     "cta": "See it in Day Trader", "page": "/"},
    {"headline": "A score from 0 to 100.",
     "body": ("The HSF Score ranks how strongly a stock's technical evidence lines up right now, from 0 to "
              "100.\n\n"
              "Higher means more of the evidence agrees. It's a ranking to start your research, not a forecast."),
     "points": ["0 to 100", "How strongly the evidence agrees", "A ranking, not a forecast"],
     "cta": "How the HSF Score works", "page": "/how-hsf-works"},
)

# Performance claims never go out (see the module docstring).
_CLAIMS = re.compile(r"\b(win|wins|winning|winners?|beat|beats|beating|guarantee\w*|profit\w*|returns?|"
                     r"outperform\w*|gains?|gained|crush\w*|moon\w*|10x|100x)\b|\d\s*%", re.I)
# The record post may say "beat SPY" and show percentages, never these.
_RECORD_BANNED = re.compile(r"\b(win|wins|winning|winners?|guarantee\w*|profit\w*|outperform\w*|crush\w*|"
                            r"moon\w*|10x|100x|proven|edge)\b", re.I)


class NotReady(RuntimeError):
    """The post's data isn't complete yet; api/ops_jobs releases its claim and tries again."""


def enabled() -> bool:
    return os.environ.get("HSF_SOCIAL_DRAFTS_ENABLED", "1").strip() != "0"


def buffer_key() -> str:
    return os.environ.get("BUFFER_API_KEY", "").strip()


def configured() -> bool:
    return bool(buffer_key())


def _et():
    from analytics import market_calendar as mc

    return mc.ET


def week_key(day: dt.date) -> str:
    y, w, _ = day.isocalendar()
    return f"{y}-W{w:02d}"


def post_time(kind: str, week: str) -> dt.datetime:
    """When a week's post is meant to go out (UTC)."""
    from api.public_recap import week_monday

    wd, h, m = POST_AT[kind]
    day = week_monday(week) + dt.timedelta(days=wd)
    return dt.datetime(day.year, day.month, day.day, h, m, tzinfo=_et()).astimezone(UTC)


def next_week_for(kind: str, now: dt.datetime) -> str:
    """The week of this kind's next post (this week's until its post time has passed)."""
    today = now.astimezone(_et()).date()
    monday = today - dt.timedelta(days=today.weekday())
    week = week_key(monday)
    week = week if now < post_time(kind, week) else week_key(monday + dt.timedelta(days=7))
    return max(week, START_WEEK.get(kind, week))


def due(kind: str, now: dt.datetime) -> Optional[str]:
    """The week to send now, or None: from 6pm ET the day before the post (recap: 1am ET on
    Saturday, after the recap publishes) until LEAD before the post time. A draft that would
    land later than that is skipped: there's no time to approve it, and the post was likely
    already made by hand (Send now still works)."""
    week = next_week_for(kind, now)
    at = post_time(kind, week).astimezone(_et())
    if kind == "recap":
        start = at.replace(hour=1, minute=0)
    else:
        start = (at - dt.timedelta(days=1)).replace(hour=18, minute=0)
    return week if start.astimezone(UTC) <= now < (at - LEAD).astimezone(UTC) else None


def check_claims(text: str, kind: Optional[str] = None) -> None:
    plain = re.sub(r"\$[A-Za-z.]+", "", text or "")  # tickers like $BEAT aren't claims
    if kind == "record":
        if RECORD_DISCLAIMER not in plain:
            raise ValueError("record post without its disclaimer")
        hit = _RECORD_BANNED.search(plain)
    else:
        hit = _CLAIMS.search(plain)
    if hit:
        raise ValueError(f"performance claim: {hit.group(0)!r}")


def _range(start: dt.date, end: dt.date) -> str:
    if start.month == end.month:
        return f"{start.strftime('%b')} {start.day}–{end.day}"
    return f"{start.strftime('%b')} {start.day}–{end.strftime('%b')} {end.day}"


# ---- composing --------------------------------------------------------------------------------
def compose_earnings(week: str, base: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    from api import earnings_week as ew
    from api.public_recap import week_monday

    monday = week_monday(week)
    base = base if base is not None else ew.build_base(monday)
    cut = ew.for_plan(base, per_day=NAMES_PER_DAY, cap=0)
    days = []
    for d in cut["days"]:
        if not d["names"]:
            continue
        day = dt.date.fromisoformat(d["date"])
        days.append({"day": day.strftime("%a"), "date": d["date"], "total": d["total"],
                     "names": [{"ticker": n["ticker"], "time": n["time"]} for n in d["names"]]})
    if not days:
        return None
    total = sum(d["total"] for d in cut["days"])
    lines = [f"{d['day']}: " + " ".join(f"${n['ticker']}" for n in d["names"]) for d in days]
    body = "Big earnings week. The most-traded names reporting:\n\n" + "\n".join(lines)
    if total >= 50:
        body += f"\n\n{(total // 50) * 50:,}+ companies report this week."
    start, end = dt.date.fromisoformat(cut["start"]), dt.date.fromisoformat(cut["end"])
    return {"kind": "earnings", "week": week, "body": body, "cta": "The week at a glance", "page": "/weekly",
            "image": {"kicker": f"Earnings · {_range(start, end)}", "headline": "Big earnings week.",
                      "sub": "The most-traded names reporting" + (f". {(total // 50) * 50:,}+ companies in all." if total >= 50 else "."),
                      "days": days}}


def compose_product(week: str) -> Dict[str, Any]:
    n = int(week.split("-W")[1])
    p = PRODUCT_POSTS[n % len(PRODUCT_POSTS)]
    return {"kind": "product", "week": week, "body": p["body"], "cta": p["cta"], "page": p["page"],
            "image": {"kicker": "What HSF does", "headline": p["headline"], "points": p["points"]}}


def _rotating(kind: str, week: str, posts, kicker: str) -> Dict[str, Any]:
    p = posts[int(week.split("-W")[1]) % len(posts)]
    return {"kind": kind, "week": week, "body": p["body"], "cta": p["cta"], "page": p["page"],
            "image": {"kicker": kicker, "headline": p["headline"], "points": p["points"]}}


def compose_spotlight(week: str) -> Dict[str, Any]:
    return _rotating("spotlight", week, SPOTLIGHT_POSTS, "Product spotlight")


def compose_explainer(week: str) -> Dict[str, Any]:
    return _rotating("explainer", week, EXPLAINER_POSTS, "How it works")


def _signed(v: float) -> str:
    return f"{v:+.1f}%" if round(v, 1) else "0.0%"


def record_days(week: str) -> tuple:
    """The Monday and Friday of the week a record post covers."""
    from api.public_recap import week_monday

    mon = week_monday(week) - dt.timedelta(weeks=RECORD_LAG_WEEKS)
    return mon, mon + dt.timedelta(days=4)


def compose_record(week: str, rows: Optional[List[Dict[str, Any]]] = None,
                   today: Optional[dt.date] = None) -> Optional[Dict[str, Any]]:
    """How every named setup did over 5 trading days, for the stocks flagged in the week
    RECORD_LAG_WEEKS back: picks, average move vs SPY, how many beat SPY, best and worst
    stock. Every setup with a scored pick is listed. Raises NotReady while any of that week's
    picks still waits for its score, so the post never goes out half counted, until
    RECORD_SCORE_GRACE_DAYS after the week: a pick still unscored by then has no price bars
    (the stock stopped trading, e.g. a buyout) and is left out and counted in the post."""
    from scan.setups import RULES_VERSION, SETUPS

    start, end = record_days(week)
    if rows is None:
        from db.setup_observations import fetch_range

        rows = fetch_range(RULES_VERSION, start, end)
    if not rows:
        return None
    unscored = sum(1 for r in rows if r.get("outcome_computed_at") is None)
    today = today or dt.datetime.now(UTC).astimezone(_et()).date()
    if unscored and today < end + dt.timedelta(days=RECORD_SCORE_GRACE_DAYS):
        raise NotReady(f"{_range(start, end)} picks aren't all scored yet")

    def num(v: Any) -> Optional[float]:
        try:
            return None if v is None else float(v) * 100
        except (TypeError, ValueError):
            return None

    scored = [r for r in rows if num(r.get("return_5d")) is not None and num(r.get("benchmark_return_5d")) is not None]
    groups = []
    for s in SETUPS:
        picks = sorted(((str(r["ticker"]).upper(), num(r["return_5d"]), num(r["return_5d"]) - num(r["benchmark_return_5d"]))
                        for r in scored if r.get("setup") == s["id"]), key=lambda p: (-p[1], p[0]))
        if not picks:
            continue
        groups.append({"id": s["id"], "name": s["name"], "picks": len(picks),
                       "beat": sum(1 for p in picks if p[2] > 0),
                       "vs_spy": round(sum(p[2] for p in picks) / len(picks), 2),
                       "best": {"ticker": picks[0][0], "move": round(picks[0][1], 1)},
                       "worst": {"ticker": picks[-1][0], "move": round(picks[-1][1], 1)}})
    if not groups:
        return None
    groups.sort(key=lambda g: (-g["vs_spy"], g["name"]))
    total = sum(g["picks"] for g in groups)
    beat = sum(g["beat"] for g in groups)
    after = sum(1 for r in scored if r.get("recomputed"))
    if after == total:
        how = "Rules run after the fact on saved scans."
    elif after:
        how = f"{after} of {total} picks found by running the rules after the fact on saved scans."
    else:
        how = ""
    span = _range(start, end)

    def line(g: Dict[str, Any], first: bool) -> str:
        if g["picks"] == 1:
            return f"{g['name']}: 1 pick, ${g['best']['ticker']} {_signed(g['vs_spy'])} vs SPY"
        avg = _signed(g["vs_spy"]) + (" vs SPY on average" if first else "")
        return (f"{g['name']}: {g['picks']} picks, {avg}, {g['beat']} beat SPY. "
                f"Best ${g['best']['ticker']} {_signed(g['best']['move'])}, "
                f"worst ${g['worst']['ticker']} {_signed(g['worst']['move'])}")

    tail = f"{total} picks, {beat} beat SPY."
    if unscored:
        tail += f" {unscored} more {'was' if unscored == 1 else 'were'} left out: no price data."
    foot = " ".join(x for x in (how, RECORD_DISCLAIMER, "Not financial advice.") if x)
    body = (f"How HSF's setups did, {span}. Every stock flagged that week, 5 trading days later, vs SPY:\n\n"
            + "\n".join(line(g, i == 0) for i, g in enumerate(groups))
            + f"\n\n{tail} Every pick, losers included, is on the daily pages.\n{foot}")
    short = (f"How HSF's setups did, {span} (5 trading days later, average vs SPY):\n\n"
             + "\n".join(f"{g['name']} {_signed(g['vs_spy'])} ({g['picks']})" for g in groups)
             + f"\n\n{tail} Losers included, every pick listed.\n"
             + " ".join(x for x in ("Rules run after the fact." if after else "", RECORD_DISCLAIMER) if x))
    return {"kind": "record", "week": week, "body": body, "short": short, "cta": "Every pick, day by day",
            "page": "/market",
            "image": {"kicker": f"Setup record · {span}", "headline": "How our setups did.",
                      "sub": "Every pick, 5 trading days later. Losers included.",
                      "setups": [{k: g[k] for k in ("name", "picks", "beat", "vs_spy", "best", "worst")} for g in groups],
                      "total": {"picks": total, "beat": beat}, "note": " ".join(x for x in (how, RECORD_DISCLAIMER) if x)}}


def compose_founding(week: str, status: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    if status is None:
        from api.founding import public_status

        status = public_status()
    tiers = [t for t in status.get("tiers") or [] if t.get("on_sale") and int(t.get("remaining") or 0) > 0]
    if not status.get("open") or not tiers:
        return None
    five = all(t.get("five_year") for t in tiers)
    seats = [{"label": t["label"], "price": f"${int(t['price_cents']) // 100:,}", "left": int(t["remaining"]),
              "of": int(t["capacity"])} for t in tiers]
    total = sum(int(t["capacity"]) for t in status.get("tiers") or [])
    lead = f"HSF's Founding {total} is open: {total} numbered memberships, one payment"
    body = lead + (", 5 years." if five else ".") + "\n\n" + "\n".join(
        f"{s['label']} {s['price']}: {s['left']} of {s['of']} left" for s in seats)
    return {"kind": "founding", "week": week, "body": body, "cta": "Seats and terms", "page": "/founding-100",
            "image": {"kicker": "Founding membership", "headline": f"The Founding {total}.",
                      "sub": "One payment" + (", 5 years." if five else ".") + " Numbered seats.", "seats": seats}}


def compose_recap(week: str, recap: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    if recap is None:
        from api.public_recap import recap as load

        recap = load(week)
    ranked = (recap or {}).get("ranked") or []
    if not ranked:
        return None
    top = ranked[:3]
    start, end = dt.date.fromisoformat(recap["start"]), dt.date.fromisoformat(recap["end"])
    body = (f"What HSF's scanner ranked most this week ({_range(start, end)}): "
            + " ".join(f"${r['ticker']}" for r in top)
            + "\n\nEvery week's rankings, recorded as they happened, plus next week's biggest earnings.")
    return {"kind": "recap", "week": week, "body": body, "cta": "The full recap", "page": f"/weekly/{week}",
            "image": {"kicker": f"Weekly recap · {_range(start, end)}", "headline": "Ranked most this week.",
                      "sub": "From HSF's daily scans. A record of rankings, not recommendations.",
                      "names": [{"ticker": r["ticker"], "name": r.get("name"), "days": int(r.get("days") or 0),
                                 "setup": r.get("setup")} for r in top]}}


def compose(kind: str, week: str) -> Optional[Dict[str, Any]]:
    if kind == "earnings":
        return compose_earnings(week)
    if kind == "product":
        return compose_product(week)
    if kind == "spotlight":
        return compose_spotlight(week)
    if kind == "explainer":
        return compose_explainer(week)
    if kind == "founding":
        return compose_founding(week)
    if kind == "record":
        return compose_record(week)
    if kind == "recap":
        return compose_recap(week)
    raise ValueError(kind)


def post_for(kind: str, week: str, *, store: bool = False) -> Optional[Dict[str, Any]]:
    """The stored post for that week, else a fresh one (stored when `store`)."""
    from db import social_posts as db

    found = db.stored_post(kind, week)
    if found:
        return found
    if not store:  # previews and images: one composition per 10 minutes
        from api.today import _cached

        return _cached(("social_post", kind, week), lambda: compose(kind, week), ttl_s=PREVIEW_TTL_S)
    post = compose(kind, week)
    if post and store:
        db.store_post(post)
        return db.stored_post(kind, week) or post
    return post


def _base_url() -> str:
    from services.lifecycle_emails import _base_url as base

    return base()


def image_url(post: Dict[str, Any]) -> str:
    return f"{_base_url()}/social/{post['kind']}/{post['week']}.png"


def tagged(page: str, source: str, kind: str, week: str) -> str:
    q = urlencode({"utm_source": source, "utm_medium": "social",
                   "utm_campaign": f"{kind}-w{week.split('-W')[1]}"})
    return f"{_base_url()}{page}?{q}"


def channel_text(post: Dict[str, Any], service: str) -> str:
    service = (service or "").lower()
    if service == "instagram":
        tags = HASHTAGS.get(post["kind"], DEFAULT_HASHTAGS)
        return f"{post['body']}\n\n{post['cta']}: link in bio.\n\n{tags}"
    link = tagged(post["page"], UTM_SOURCE.get(service, service or "social"), post["kind"], post["week"])
    body = post.get("short") if service == "threads" and post.get("short") else post["body"]
    return f"{body}\n\n{post['cta']}:\n{link}"


def preview(kind: str, week: str) -> Optional[Dict[str, Any]]:
    try:
        post = post_for(kind, week)
    except NotReady:
        return None
    if not post:
        return None
    texts = {s: channel_text(post, s) for s in ("threads", "linkedin", "instagram")}
    try:
        for t in texts.values():
            check_claims(t, kind)
        problem = None
    except ValueError as e:
        problem = str(e)
    return {"kind": kind, "week": week, "post_at": post_time(kind, week).isoformat(), "image_url": image_url(post),
            "texts": texts, "problem": problem}


# ---- Buffer -----------------------------------------------------------------------------------
class BufferError(RuntimeError):
    pass


def _gql(query: str, variables: Optional[Dict[str, Any]] = None, *, session=None) -> Dict[str, Any]:
    if session is None:
        import httpx as session  # in api/requirements.txt
    res = session.post(BUFFER_API, json={"query": query, "variables": variables or {}}, timeout=20,
                       headers={"Authorization": f"Bearer {buffer_key()}", "Content-Type": "application/json"})
    if res.status_code >= 300:
        raise BufferError(f"HTTP {res.status_code}")
    data = res.json()
    if data.get("errors"):
        raise BufferError(str(data["errors"][0].get("message") or "error")[:200])
    return data.get("data") or {}


def channels(*, session=None) -> List[Dict[str, Any]]:
    """Every Buffer channel on the account: {id, name, service}."""
    orgs = (_gql("query { account { organizations { id } } }", session=session).get("account") or {}).get("organizations") or []
    wanted = {s.strip().lower() for s in os.environ.get("HSF_SOCIAL_CHANNELS", "").split(",") if s.strip()}
    out = []
    for org in orgs:
        q = "query { channels(input: { organizationId: %s }) { id name service } }" % json.dumps(str(org["id"]))
        found = _gql(q, session=session).get("channels") or []
        for c in found:
            service = str(c.get("service") or "").lower()
            if not wanted or service in wanted:
                out.append({"id": str(c["id"]), "name": c.get("name") or "", "service": service})
    return out


CREATE = """mutation($input: CreatePostInput!) {
  createPost(input: $input) {
    __typename
    ... on PostActionSuccess { post { id } }
    ... on MutationError { message }
  }
}"""


def draft_input(post: Dict[str, Any], channel: Dict[str, Any], due_at: dt.datetime) -> Dict[str, Any]:
    service = channel["service"]
    data: Dict[str, Any] = {"text": channel_text(post, service), "channelId": channel["id"],
                            "schedulingType": "automatic", "mode": "customScheduled",
                            "dueAt": due_at.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                            "saveToDraft": True, "assets": [{"image": {"url": image_url(post)}}]}
    if service == "instagram":
        data["metadata"] = {"instagram": {"type": "post", "shouldShareToFeed": True}}
    elif service == "threads":
        data["metadata"] = {"threads": {"type": "post", "topic": TOPIC.get(post["kind"], "Stocks")}}
    return data


def create_draft(post: Dict[str, Any], channel: Dict[str, Any], due_at: dt.datetime, *, session=None) -> str:
    out = (_gql(CREATE, {"input": draft_input(post, channel, due_at)}, session=session).get("createPost") or {})
    if out.get("post") and out["post"].get("id"):
        return str(out["post"]["id"])
    raise BufferError(str(out.get("message") or out.get("__typename") or "no post id")[:200])


def send(kind: str, week: str, *, now: Optional[dt.datetime] = None, session=None) -> Dict[str, Any]:
    """Send one week's post to every channel that doesn't have its draft yet. Raises when a
    channel failed and can still be retried, so api/ops_jobs tries again on its next pass."""
    from db import social_posts as db

    now = now or dt.datetime.now(UTC)
    if not configured():
        return {"sent": 0, "skipped": "no_buffer_key"}
    post = post_for(kind, week, store=True)
    if not post:
        return {"sent": 0, "skipped": "nothing_to_post"}
    try:
        for s in ("threads", "linkedin", "instagram"):
            check_claims(channel_text(post, s), kind)
    except ValueError as e:
        log.warning(json.dumps({"event": "social_post_refused", "kind": kind, "week": week, "why": str(e)}))
        return {"sent": 0, "skipped": "claim_check", "why": str(e)}
    chans = channels(session=session)
    if not chans:
        return {"sent": 0, "skipped": "no_channels"}
    done = db.drafts_for(kind, week)
    due_at = max(post_time(kind, week), now + dt.timedelta(minutes=30))
    counts: Dict[str, Any] = {"sent": 0, "already": 0, "failed": 0, "gave_up": 0}
    for ch in chans:
        row = done.get(ch["id"]) or {}
        if row.get("status") == "drafted":
            counts["already"] += 1
            continue
        if int(row.get("attempts") or 0) >= MAX_ATTEMPTS:
            counts["gave_up"] += 1
            continue
        try:
            db.record(kind, week, ch, buffer_id=create_draft(post, ch, due_at, session=session))
            counts["sent"] += 1
        except Exception as e:
            db.record(kind, week, ch, error=f"{type(e).__name__}: {e}")
            counts["failed"] += 1
            log.warning(json.dumps({"event": "social_draft_failed", "kind": kind, "service": ch["service"],
                                    "error": type(e).__name__}))
    if counts["failed"]:
        raise BufferError(f"{counts['failed']} channel(s) failed")
    return counts


def status() -> Dict[str, Any]:
    """For Admin > Marketing: setup state, the next post of each kind, and recent drafts."""
    from db import social_posts as db

    now = dt.datetime.now(UTC)
    out: Dict[str, Any] = {"configured": configured(), "enabled": enabled(), "channels": [], "channel_error": None,
                           "posts": [], "recent": []}
    if out["configured"]:
        try:
            out["channels"] = [{"name": c["name"], "service": c["service"]} for c in channels()]
        except Exception as e:
            out["channel_error"] = f"{type(e).__name__}: {e}"[:200]
    for kind in KINDS:
        week = next_week_for(kind, now)
        try:
            p = preview(kind, week)
        except Exception:
            p = None
        drafts = db.drafts_for(kind, week)
        out["posts"].append({"kind": kind, "week": week, "post_at": post_time(kind, week).isoformat(),
                             "preview": p, "drafted": sum(1 for r in drafts.values() if r.get("status") == "drafted"),
                             "failed": sum(1 for r in drafts.values() if r.get("status") == "failed")})
    out["recent"] = [{**r, "updated_at": str(r.get("updated_at") or "")} for r in db.recent(20)]
    return out
