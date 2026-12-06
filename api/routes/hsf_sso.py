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


class HsfConnectBody(BaseModel):
    connect_ticket: str = Field(min_length=20, max_length=2048)
    code: str = Field(pattern=r"^\s*\d{6}\s*$", description="The 6-digit code HSF emailed to the account's address")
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
    def _signed_in(username: str, settings, client: Optional[str]) -> Dict[str, Any]:
        from api import store

        account = store.get_account(username)
        if not account or account.get("is_active") is False:
            raise HTTPException(403, "This account is turned off. Contact support.")
        _record_login(username)
        return {"status": "signed_in", "email": username, **_token_pair(username, settings, client, account)}

    @app.post("/v1/auth/hsf", response_model=models.HsfSignIn, response_model_exclude_none=True,
              responses={400: {"description": "Expired or reused code, or an unexpected callback URL"},
                         403: {"description": "HS Finest email not confirmed, or the account is turned off"},
                         409: {"description": "This HSF account is linked to a different HS Finest account"},
                         429: {"description": "Too many confirmation codes sent to this address this hour"},
                         502: {"description": "accounts.hsfinest.com unreachable"},
                         503: {"description": "Sign in with HS Finest isn't configured, or the code email couldn't be sent"}})
    def hsf_sign_in(body: HsfCodeBody, request: Request,
                    _l: None = Depends(ratelimit.limit("login"))) -> Dict[str, Any]:
        """Finish "Sign in with HS Finest": swap the code (server to server), then sign in the linked
        account; for an existing HSF account that isn't linked yet, email it a code and answer
        confirm_email with a connect ticket; for a new person, answer needs_signup with a ticket."""
        settings = _settings(request)
        try:
            identity = hsf_sso.identify(body.code, body.code_verifier, body.redirect_uri)
            status, username = hsf_sso.match(identity)
            if status == hsf_sso.CONFIRM:
                return {"status": status, "email": identity.email,
                        "connect_ticket": hsf_sso.start_connect(identity, username, settings)}
        except hsf_sso.HsfSignInError as e:
            raise _fail(e) from None
        if status == hsf_sso.SIGNUP:
            return {"status": status, "email": identity.email,
                    "signup_ticket": hsf_sso.signup_ticket(identity, settings)}
        return _signed_in(username, settings, body.client)

    @app.post("/v1/auth/hsf/connect", response_model=models.HsfSignIn, response_model_exclude_none=True,
              responses={400: {"description": "Wrong code (can be retried)"},
                         403: {"description": "The account is turned off"},
                         409: {"description": "This HSF account is linked to a different HS Finest account"},
                         410: {"description": "Ticket expired, or the code was used, replaced or tried too often"}})
    def hsf_connect(body: HsfConnectBody, request: Request,
                    _l: None = Depends(ratelimit.limit("verify"))) -> Dict[str, Any]:
        """Connect an HS Finest account to an existing HSF account with the code HSF emailed to the
        account's address (after POST /v1/auth/hsf answered confirm_email), then sign in."""
        settings = _settings(request)
        try:
            username = hsf_sso.finish_connect(body.connect_ticket, body.code.strip(), settings)
        except hsf_sso.HsfSignInError as e:
            raise _fail(e) from None
        return _signed_in(username, settings, body.client)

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
