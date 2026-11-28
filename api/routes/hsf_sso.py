"""Sign in with HS Finest (accounts.hsfinest.com). The logic lives in api/hsf_sso.py."""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from api import hsf_sso, models, ratelimit
from api.deps import _settings, _token_pair, _track
from utils.swallowed import swallowed

log = logging.getLogger("hsf_api")


class HsfCodeBody(BaseModel):
    code: str = Field(min_length=8, max_length=512, description="The one-time code accounts.hsfinest.com sent back")
    code_verifier: str = Field(min_length=43, max_length=128, description="PKCE verifier the website made for this sign-in")
    redirect_uri: str = Field(min_length=8, max_length=300, description="The callback URL used for this sign-in")
    client: Optional[str] = Field(default=None, max_length=80)


class HsfSignupBody(BaseModel):
    signup_ticket: str = Field(min_length=20, max_length=2048)
    accept_terms: bool = Field(description="The sign-up agreement checkbox (Terms of Service and research-only use)")
    client: Optional[str] = Field(default=None, max_length=80)
    attribution: Optional[Dict[str, str]] = Field(default=None, description="Web sign-ups: first-visit utm_* tags and referrer")


def _fail(e: hsf_sso.HsfSignInError) -> HTTPException:
    return HTTPException(e.status, str(e))


def _record_login(username: str) -> None:
    from db.users import record_login_attempt

    try:
        record_login_attempt(username, success=True, failure_reason=None)
    except Exception as _ignored:
        swallowed("api.routes.hsf_sso.record_login", _ignored)


def register(app: FastAPI) -> None:
    @app.post("/v1/auth/hsf", response_model=models.HsfSignIn, response_model_exclude_none=True,
              responses={400: {"description": "Expired or reused code, or an unexpected callback URL"},
                         403: {"description": "HS Finest email not confirmed, or the account is turned off"},
                         409: {"description": "This HSF account is linked to a different HS Finest account"},
                         502: {"description": "accounts.hsfinest.com unreachable"},
                         503: {"description": "Sign in with HS Finest isn't configured"}})
    def hsf_sign_in(body: HsfCodeBody, request: Request,
                    _l: None = Depends(ratelimit.limit("login"))) -> Dict[str, Any]:
        """Finish "Sign in with HS Finest": swap the code (server to server, with HSF's client secret),
        then sign in the linked or same-email account, or answer needs_signup with a ticket."""
        from api import store

        settings = _settings(request)
        try:
            identity = hsf_sso.identify(body.code, body.code_verifier, body.redirect_uri)
            username = hsf_sso.match(identity)
        except hsf_sso.HsfSignInError as e:
            raise _fail(e) from None
        if username is None:
            return {"status": "needs_signup", "email": identity.email,
                    "signup_ticket": hsf_sso.signup_ticket(identity, settings)}
        account = store.get_account(username)
        if not account or account.get("is_active") is False:
            raise HTTPException(403, "This account is turned off. Contact support.")
        _record_login(username)
        return {"status": "signed_in", "email": username, **_token_pair(username, settings, body.client, account)}

    @app.post("/v1/auth/hsf/signup", response_model=models.HsfSignupResult, status_code=201,
              responses={400: {"description": "Agreement not accepted, or the ticket expired"},
                         409: {"description": "An HSF account already exists for this email or HS Finest account"}})
    def hsf_sign_up(body: HsfSignupBody, request: Request, background: BackgroundTasks,
                    _l: None = Depends(ratelimit.limit("signup"))) -> Dict[str, Any]:
        """Create the HSF account for a new person who signed in with HS Finest, after the usage
        agreement. The email counts as confirmed, so the free Pro trial starts now."""
        from api import legal, referrals
        from services.lifecycle_emails import send_welcome

        settings = _settings(request)
        if not body.accept_terms:
            raise HTTPException(400, "Please confirm the usage agreement to continue.")
        try:
            identity = hsf_sso.read_ticket(body.signup_ticket, settings)
            res = hsf_sso.create_account(identity)
        except hsf_sso.HsfSignInError as e:
            raise _fail(e) from None
        legal.record_signup(res["email"])
        if body.attribution is not None:
            _track(body.attribution, "signup_completed", username=res["email"], plan="basic")
            referrals.credit_signup(body.attribution, res["email"])
        background.add_task(send_welcome, res["email"])
        trial = res.get("trial_ends")
        return {**_token_pair(res["email"], settings, body.client), "email": res["email"],
                "trial_ends": trial.isoformat() if trial else None}
