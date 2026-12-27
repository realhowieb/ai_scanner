"""Marketing endpoints: the weekly-setups email list, the public weekly recap and the
admin Marketing report (with the confirmed-list CSV export)."""
from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Path, Query
from fastapi.responses import Response

from api import models, ratelimit
from api.deps import _ADMIN
from api.routes.admin import _admin, _analytics
from api.scans import json_safe

_TAG = "admin (admins only)"
_EXTRA = {"x-internal": True}
CHECK_INBOX = "Check your inbox: we sent a link to confirm your email."
WAITLIST_JOINED = {"tollguard": "You're on the list. We'll email you when TollGuard is available."}


def register(app: FastAPI) -> None:
    @app.post("/v1/public/waitlist", response_model=models.ListSubscribeResult,
              responses={422: {"description": "Not an email address"}, 429: {"description": "Too many sign-ups from this address"},
                         503: {"description": "Couldn't save"}}, summary="Join a product's waitlist")
    def waitlist(body: models.WaitlistJoin, _l: None = Depends(ratelimit.limit("list_signup"))) -> Dict[str, Any]:
        """Joins the waitlist for a product that isn't available yet (hsfinest.com/tollguard). Sends no
        email. Answers the same way whether or not the address was already on it."""
        from db.marketing_list import normalize_email
        from db.waitlist import join

        email = normalize_email(body.email)
        if not email:
            raise HTTPException(422, "That doesn't look like an email address.")
        done = {"ok": True, "message": WAITLIST_JOINED[body.product]}
        if body.website:  # bots fill every field; people never see this one
            return done
        if join(email, body.product, body.surface or "web") is None:
            raise HTTPException(503, "Couldn't save that right now. Please try again in a minute.")
        return done

    @app.get("/v1/public/list", response_model=models.ListConfig, summary="Whether the email list form is open")
    def list_config() -> Dict[str, Any]:
        from services.marketing_list import enabled

        return {"enabled": enabled()}

    @app.post("/v1/public/subscribe", response_model=models.ListSubscribeResult,
              responses={422: {"description": "Not an email address"}, 429: {"description": "Too many sign-ups"},
                         503: {"description": "List closed or unavailable"}},
              summary="Join the weekly setups email list (double opt-in)")
    def subscribe(body: models.ListSubscribe, tasks: BackgroundTasks,
                  _l: None = Depends(ratelimit.limit("list_signup"))) -> Dict[str, Any]:
        """Sends one confirm email; the address joins the list only after the link is opened.
        Answers the same way whether or not the address was already on the list."""
        from db.marketing_list import normalize_email
        from db.marketing_list import subscribe as add
        from services.marketing_list import enabled, send_confirm
        from ui.acquisition import attribution_from_params

        if not enabled():
            raise HTTPException(503, "The email list isn't open right now.")
        email = normalize_email(body.email)
        if not email:
            raise HTTPException(422, "That doesn't look like an email address.")
        if body.website:  # bots fill every field; people never see this one
            return {"ok": True, "message": CHECK_INBOX}
        params = {str(k)[:40]: str(v)[:200] for k, v in (body.attribution or {}).items()}
        result = add(email, attribution_from_params(params, params.get("referrer")), body.surface or "web")
        if result is None:
            raise HTTPException(503, "Couldn't save that right now. Please try again in a minute.")
        if result["send_confirm"]:
            tasks.add_task(send_confirm, email, result["token"])
        return {"ok": True, "message": CHECK_INBOX}

    _LINK = {400: {"description": "Invalid link"}, 429: {"description": "Too many attempts"}}

    def _state(row: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        from ui.log_privacy import mask_email

        if not row:
            raise HTTPException(400, "This link isn't valid. Sign up again from the HSF home page.")
        return {"email": mask_email(row["email"]), "status": row["status"]}

    @app.get("/v1/public/subscribe/status", response_model=models.ListStatus, responses=_LINK,
             summary="Email list status behind a confirm or unsubscribe link")
    def list_status(t: str = Query(min_length=10, max_length=64),
                    _l: None = Depends(ratelimit.limit("unsubscribe"))) -> Dict[str, Any]:
        """Changes nothing (mail scanners open links); the page asks for a click."""
        from db.marketing_list import lookup

        return _state(lookup(t))

    @app.post("/v1/public/subscribe/action", response_model=models.ListStatus, responses=_LINK,
              summary="Confirm or unsubscribe with an emailed link")
    def list_action(body: models.ListAction, tasks: BackgroundTasks,
                    _l: None = Depends(ratelimit.limit("unsubscribe"))) -> Dict[str, Any]:
        from db.marketing_list import confirm, unsubscribe
        from services.marketing_list import sync_confirmed, sync_unsubscribed

        row = confirm(body.token) if body.action == "confirm" else unsubscribe(body.token)
        state = _state(row)
        if row and row.get("changed"):
            tasks.add_task(sync_confirmed if row["status"] == "confirmed" else sync_unsubscribed, row["email"])
        return state

    @app.get("/v1/public/weekly", response_model=models.PublicRecapIndex, summary="The latest weekly recap (public)")
    def weekly_index() -> Dict[str, Any]:
        from api.public_recap import public_index

        return public_index()

    @app.get("/v1/public/weekly/{week}", response_model=models.PublicRecap,
             responses={404: {"description": "No recap for that week"}}, summary="One week's recap (public)")
    def weekly(week: str = Path(pattern=r"^\d{4}-W\d{2}$")) -> Dict[str, Any]:
        from api.public_recap import BadWeek, recap

        try:
            found = recap(week)
        except BadWeek as e:
            raise HTTPException(404, str(e)) from None
        if not found:
            raise HTTPException(404, "There's no recap for that week yet.")
        return found

    @app.get("/v1/public/track-record", response_model=models.PublicRecord,
             responses={429: {"description": "Too many requests"}, 503: {"description": "Results unavailable"}},
             summary="Every HSF daily top pick and how it did vs the S&P 500 (public)")
    def public_track_record(_l: None = Depends(ratelimit.limit("share"))) -> Dict[str, Any]:
        """Each trading day's first scan, its top 10 by HSF Score, frozen when the scan ran,
        shown once its 5 trading days are over: return, SPY over the same days, and the
        difference, losers included. The verdict is computed from a day-clustered bootstrap
        and says "no edge proven yet" unless the evidence clearly says otherwise."""
        from api.public_record import public_record

        try:
            return json_safe(public_record())
        except Exception:
            raise HTTPException(503, "The track record isn't available right now.") from None

    @app.get("/v1/public/setups", response_model=models.SetupRecord,
             responses={429: {"description": "Too many requests"}, 503: {"description": "Setups unavailable"}},
             summary="Named rules-based setups and how each has done (public)")
    def public_setups(_l: None = Depends(ratelimit.limit("share"))) -> Dict[str, Any]:
        """Every named setup's plain rules, and its record so far: each stock counted once per
        setup per day, scored from that day's close to 5 trading days later (best high for
        "reached +4%"), vs SPY over the same days, losers included. Fewer than min_picks
        matured picks shows the count only. Ordered by number of picks, never by results."""
        from analytics.setup_record import public_setups as load

        try:
            return json_safe(load())
        except Exception:
            raise HTTPException(503, "The setup record isn't available right now.") from None

    @app.get("/v1/public/tickers", response_model=models.PublicTickerIndex,
             responses={429: {"description": "Too many requests"}, 503: {"description": "Index unavailable"}},
             summary="Stocks with a public ticker page: setup history or in the latest scan (public)")
    def public_tickers(_l: None = Depends(ratelimit.limit("ticker_pages"))) -> Dict[str, Any]:
        """Every stock that has matched a named setup since the record began, or has a row in
        the latest scan, most sightings first, with its sector and today's matched setups.
        The website's /ticker index and sitemap are built from it. Cached 30 minutes."""
        from api.ticker_pages import index

        try:
            return json_safe(index())
        except Exception:
            raise HTTPException(503, "The ticker index isn't available right now.") from None

    @app.get("/v1/public/tickers/{ticker}", response_model=models.PublicTickerPage,
             responses={404: {"description": "Not a listed US stock"}, 429: {"description": "Too many requests"},
                        503: {"description": "Page unavailable"}},
             summary="A stock's public ticker page: setup check, setup record, its past setups (public)")
    def public_ticker(ticker: str = Path(pattern=r"^[A-Za-z0-9][A-Za-z0-9.\-]{0,9}$"),
                      _l: None = Depends(ratelimit.limit("ticker_pages"))) -> Dict[str, Any]:
        """The six named setups checked against the stock's row in the latest scan (each rule
        with its number), each matched setup's record across all stocks, the stock's own past
        sightings with 5-day results (losers included), market condition, sector strength and
        next earnings. Never the HSF Score, reasons, risks or trade plan. Cached 15 minutes."""
        from api.ticker_pages import UnknownTicker, page

        try:
            return json_safe(page(ticker))
        except UnknownTicker:
            raise HTTPException(404, "We don't have that stock.") from None
        except Exception:
            raise HTTPException(503, "This page isn't available right now.") from None

    @app.get("/v1/public/market-days", response_model=models.PublicMarketDayIndex,
             responses={429: {"description": "Too many requests"}, 503: {"description": "Index unavailable"}},
             summary="Trading days with a public market page (public)")
    def public_market_days(_l: None = Depends(ratelimit.limit("market_days"))) -> Dict[str, Any]:
        """Every finished trading day on which a named setup flagged a stock, newest first,
        with its pick counts. The website's /market index and sitemap use it. Cached 30 minutes."""
        from api.market_days import index

        try:
            return json_safe(index())
        except Exception:
            raise HTTPException(503, "The market days list isn't available right now.") from None

    @app.get("/v1/public/market-days/{day}", response_model=models.PublicMarketDay,
             responses={404: {"description": "No page for that day"}, 429: {"description": "Too many requests"},
                        503: {"description": "Page unavailable"}},
             summary="One trading day: the setups flagged and how each stock did over 5 days (public)")
    def public_market_day(day: str = Path(pattern=r"^\d{4}-\d{2}-\d{2}$"),
                          _l: None = Depends(ratelimit.limit("market_days"))) -> Dict[str, Any]:
        """Every stock a named setup flagged that day, grouped by setup, with the next 5 trading
        days (move, vs SPY, deepest dip; losers included), the market condition going in and
        the index closes. Published after the close. Never the HSF Score. Cached 30 minutes."""
        from api.market_days import UnknownDay, page

        try:
            return json_safe(page(day))
        except UnknownDay:
            raise HTTPException(404, "There's no market page for that day.") from None
        except Exception:
            raise HTTPException(503, "This page isn't available right now.") from None

    @app.get("/v1/market/condition", response_model=models.MarketCondition,
             responses={429: {"description": "Too many requests"}},
             summary="Market condition: Trending up, Choppy or Risk-off (public)")
    def market_condition(_l: None = Depends(ratelimit.limit("share"))) -> Dict[str, Any]:
        """One transparent rule from SPY's daily closes (20- and 50-day averages and 20-day
        volatility), the same one the Track record splits results by. available=false when
        SPY prices can't be loaded; it is never guessed."""
        from api.market_condition import current

        return current()

    @app.get("/v1/market/sectors", response_model=models.SectorStrength,
             responses={429: {"description": "Too many requests"}},
             summary="Sector strength: each sector ETF's 20 sessions vs SPY, ranked (public)")
    def market_sectors(_l: None = Depends(ratelimit.limit("share"))) -> Dict[str, Any]:
        """Context only: the 11 S&P sector ETFs' last-20-session return minus SPY's, best first.
        It never changes the HSF Score or the order of results (setups in the strongest sectors
        did not do better in past scans). available=false when prices can't be loaded."""
        from api.sector_strength import current as sectors_now

        return json_safe(sectors_now())

    @app.get("/v1/admin/marketing", response_model=models.AdminMarketing, responses=_ADMIN, tags=[_TAG],
             openapi_extra=_EXTRA, summary="Where visitors, list sign-ups, accounts and sales come from")
    def admin_marketing(days: int = 30, _a: Dict[str, Any] = Depends(_admin)) -> Dict[str, Any]:
        from api.marketing_report import marketing

        return _analytics(lambda: marketing(days))

    @app.get("/v1/admin/marketing/subscribers.csv", responses={**_ADMIN, 200: {"content": {"text/csv": {}}}},
             tags=[_TAG], openapi_extra=_EXTRA, response_class=Response,
             summary="Confirmed email-list addresses as CSV (for a newsletter tool import)")
    def admin_subscribers_csv(status: str = Query("confirmed", pattern="^(confirmed|pending|unsubscribed|all)$"),
                              _a: Dict[str, Any] = Depends(_admin)) -> Response:
        from api.marketing_report import subscribers_csv
        from db.marketing_list import all_rows

        return Response(subscribers_csv(all_rows(), status=status), media_type="text/csv",
                        headers={"content-disposition": f'attachment; filename="hsf-email-list-{status}.csv"',
                                 "cache-control": "no-store"})

    _KIND = r"^(earnings|spotlight|product|explainer|record|founding|recap)$"

    @app.get("/v1/public/social/{kind}/{week}", response_model=models.PublicSocialPost,
             responses={404: {"description": "No such post"}}, summary="What a weekly social post's image shows (public)")
    def social_post(kind: str = Path(pattern=_KIND), week: str = Path(pattern=r"^\d{4}-W\d{2}$")) -> Dict[str, Any]:
        """The stored post, or the next one of that kind (nothing else is composed on request)."""
        import datetime as dt

        from api.public_recap import BadWeek
        from db import social_posts as db
        from services import social_posts as sp

        post = db.stored_post(kind, week)
        if not post:
            try:
                if week != sp.next_week_for(kind, dt.datetime.now(dt.timezone.utc)):
                    raise HTTPException(404, "No such post.")
                post = sp.post_for(kind, week)
            except (BadWeek, sp.NotReady):
                raise HTTPException(404, "No such post.") from None
        if not post:
            raise HTTPException(404, "No such post.")
        return {"kind": post["kind"], "week": post["week"], "image": post.get("image") or {}}

    @app.get("/v1/admin/marketing/social", response_model=models.AdminSocial, responses=_ADMIN, tags=[_TAG],
             openapi_extra=_EXTRA, summary="Weekly social drafts: Buffer setup, next posts and recent sends")
    def admin_social(_a: Dict[str, Any] = Depends(_admin)) -> Dict[str, Any]:
        from services.social_posts import status

        return status()

    @app.post("/v1/admin/marketing/social/{kind}", response_model=models.SocialSendResult, responses=_ADMIN,
              tags=[_TAG], openapi_extra=_EXTRA, summary="Send the next post of one kind to Buffer as drafts now")
    def admin_social_send(kind: str = Path(pattern=_KIND), _a: Dict[str, Any] = Depends(_admin)) -> Dict[str, Any]:
        """Channels that already have this week's draft are skipped."""
        import datetime as dt

        from services import social_posts as sp

        now = dt.datetime.now(dt.timezone.utc)
        try:
            return sp.send(kind, sp.next_week_for(kind, now), now=now)
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"[:200]}
