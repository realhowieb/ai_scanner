"""Sign-up, email verification, passwords, email preferences, billing links, data export and account deletion."""
from __future__ import annotations

import datetime as dt
from typing import Any, Dict, Literal, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from api import account as acct
from api import models, ratelimit
from api.deps import (
    _AUTH,
    _fresh_account,
    _me_out,
    _settings,
    _token_pair,
    _track,
    _user,
    current_account,
    forget_account,
)
from api.scans import json_safe
from utils.swallowed import swallowed


class SignupBody(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=256)
    username: Optional[str] = Field(default=None, max_length=40, description=(
        "Display name, shown in the app; can also be used to sign in on the web. Optional: made from the email when left out"))
    accept_terms: bool = Field(description="The sign-up agreement checkbox (Terms of Service and research-only use)")
    client: Optional[str] = Field(default=None, max_length=80)
    attribution: Optional[Dict[str, str]] = Field(
        default=None, description="Web sign-ups: first-visit utm_* tags and referrer, for the acquisition funnel")
    turnstile_token: Optional[str] = Field(default=None, max_length=2048, description=(
        "Cloudflare Turnstile token from the sign-up form; required when the server has Turnstile on"))


class TokenBody(BaseModel):
    token: str = Field(min_length=10, max_length=128)


class EmailBody(BaseModel):
    email: str = Field(min_length=3, max_length=254)


class ResetRequestBody(EmailBody):
    turnstile_token: Optional[str] = Field(default=None, max_length=2048, description=(
        "Cloudflare Turnstile token from the form; required when the server has Turnstile on"))


class ResetConfirmBody(BaseModel):
    token: str = Field(min_length=10, max_length=128)
    new_password: str = Field(min_length=1, max_length=256)


class EmailLinkConfirmBody(BaseModel):
    token: str = Field(min_length=10, max_length=128)
    client: Optional[str] = Field(default=None, max_length=80)


class PasswordChangeBody(BaseModel):
    current_password: str = Field(min_length=1, max_length=256)
    new_password: str = Field(min_length=1, max_length=256)


class EmailPrefsUpdate(BaseModel):
    digest: Optional[bool] = None
    evening: Optional[bool] = None
    alerts: Optional[bool] = None
    weekly: Optional[bool] = None
    tips: Optional[bool] = None
    earnings: Optional[bool] = None


class CheckoutBody(BaseModel):
    plan: str = Field(pattern="^(pro|premium)$")
    interval: str = Field(default="month", pattern="^(month|year)$")


class PortalBody(BaseModel):
    flow: Optional[str] = Field(default=None, pattern="^cancel$", description="'cancel' opens the cancellation screen")


_RESET_SENT = ("If that email is registered, a reset link has been sent. "
               "Check your inbox (and spam folder).")
_LINK_SENT = ("If that email has an HSF account, a sign-in link is on its way. "
              "It works once and expires in 15 minutes.")


def register(app: FastAPI) -> None:
    @app.get("/v1/me/referrals", response_model=models.Referrals,
             responses={**_AUTH, 503: {"description": "Invites are switched off or storage is unavailable"}},
             summary="Your invite link")
    def my_referrals(account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        """Your invite code and sign-up link, how many people joined with it, and your free Pro
        time. Each friend who signs up with the link and confirms their email gives you both
        `reward_days` of Pro."""
        from api import referrals

        if not referrals.enabled():
            raise HTTPException(503, "Invites are switched off right now.")
        try:
            return referrals.summary(_user(account))
        except Exception as e:
            raise HTTPException(503, "Your invite link isn't available right now. Try again later.") from e

    @app.post("/v1/auth/signup", response_model=models.SignupResult, status_code=201,
              responses={400: {"description": "Invalid input, password rule or failed security check"}, 409: {"description": "Email or username taken"},
                         429: {"description": "Too many sign-ups from this address"}})
    def signup(body: SignupBody, request: Request, _l: None = Depends(ratelimit.limit("signup"))) -> Dict[str, Any]:
        """Create a Starter (free) account (same rules as the web form) and sign in. A verification
        email is sent; verifying is needed to upgrade and for alert emails."""
        from api import turnstile
        from api.hsf_sso import refuse_passwords

        refuse_passwords()  # new accounts are HS Finest accounts (POST /v1/auth/hsf/signup)
        turnstile.verify(body.turnstile_token, ratelimit.client_ip(request), action="signup")
        res = acct.signup(body.email, body.password, body.username, body.accept_terms)
        from api import legal

        legal.record_signup(res["email"])
        if body.attribution is not None:
            _track(body.attribution, "signup_completed", username=res["email"], plan="basic")
            from api import referrals

            referrals.credit_signup(body.attribution, res["email"])
        return {**_token_pair(res["email"], _settings(request), body.client),
                "email": res["email"], "verification_sent": res["verification_sent"]}

    @app.post("/v1/auth/verify-email", response_model=models.Message,
              responses={400: {"description": "Invalid or expired link"}})
    def verify_email(body: TokenBody, background: BackgroundTasks,
                     _l: None = Depends(ratelimit.limit("verify"))) -> Dict[str, Any]:
        """Confirm an email address with the token from the verification link. An account that
        signed up with an invite link starts the free Pro month for both people here; any other
        new Starter account starts its free Pro trial (HSF_NEW_TRIAL_DAYS). The
        welcome email (once per account) goes out after the response."""
        from api import referrals
        from services.lifecycle_emails import send_welcome

        email = acct.verify_email(body.token)
        rewarded = referrals.reward_on_verify(email)
        # Without an invite reward, a new account starts its free Pro trial here (once).
        trial = None if rewarded else referrals.start_new_trial(email)
        background.add_task(send_welcome, email)
        if rewarded:
            forget_account(email)
            return {"message": f"Email verified. You and your friend each get {referrals.reward_days()} days of Pro."
                    if referrals.reward_days() else "Email verified."}
        if trial:
            forget_account(email)
            return {"message": f"Email verified. Your {referrals.new_trial_days()} days of free Pro have started."}
        return {"message": "Email verified."}

    @app.post("/v1/me/verify-email", response_model=models.Message,
              responses={401: {"description": "Not signed in"},
                         503: {"description": "Email verification status or sending temporarily unavailable"}})
    def resend_verification(account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        """Send a new verification link to the signed-in account's email (3 per hour)."""
        user = _user(account)
        if acct.verification_status(user):  # VerificationUnavailable answers 503
            return {"message": "Your email is already verified."}
        ratelimit.check("verify_resend", user)
        if not acct.send_verification(user):
            raise HTTPException(503, "We couldn't send the email right now. Try again later.")
        return {"message": "Verification email sent. Check your inbox (and spam)."}

    @app.post("/v1/auth/password-reset", response_model=models.Message, status_code=202,
              responses={400: {"description": "Security check failed (Turnstile)"},
                         429: {"description": "Too many requests from this address"}})
    def password_reset(body: ResetRequestBody, request: Request,
                       _l: None = Depends(ratelimit.limit("password_reset"))) -> Dict[str, Any]:
        """Email a reset link. Same answer whether or not the account exists."""
        from api import turnstile
        from api.hsf_sso import refuse_passwords

        refuse_passwords()
        turnstile.verify(body.turnstile_token, ratelimit.client_ip(request), action="password_reset")
        acct.request_password_reset(body.email)
        return {"message": _RESET_SENT}

    @app.post("/v1/auth/email-link", response_model=models.Message, status_code=202,
              responses={400: {"description": "Security check failed (Turnstile) or invalid email"},
                         429: {"description": "Too many requests from this address"}})
    def email_link(body: ResetRequestBody, request: Request,
                   _l: None = Depends(ratelimit.limit("email_link"))) -> Dict[str, Any]:
        """Email a one-time sign-in link (valid 15 minutes). Same answer whether or not the account exists."""
        from api import turnstile
        from api.hsf_sso import refuse_passwords

        refuse_passwords()
        turnstile.verify(body.turnstile_token, ratelimit.client_ip(request), action="email_link")
        acct.request_sign_in_link(body.email)
        return {"message": _LINK_SENT}

    @app.post("/v1/auth/email-link/confirm", response_model=models.TokenPair,
              responses={400: {"description": "Invalid, expired or used link"}})
    def email_link_confirm(body: EmailLinkConfirmBody, request: Request,
                           _l: None = Depends(ratelimit.limit("verify"))) -> Dict[str, Any]:
        """Sign in with the token from an emailed sign-in link; answers a token pair like /v1/auth/login."""
        from api.hsf_sso import refuse_passwords
        from db.users import record_login_attempt

        refuse_passwords()
        username = acct.consume_sign_in_link(body.token)
        pair = _token_pair(username, _settings(request), body.client)
        try:
            record_login_attempt(username, success=True, failure_reason=None)
        except Exception as _ignored:
            swallowed("api.routes.account.register.email_link_confirm", _ignored)
        return pair

    @app.post("/v1/me/sign-out-everywhere", status_code=204, responses=_AUTH)
    def sign_out_everywhere(account: Dict[str, Any] = Depends(current_account)) -> None:
        """Sign this account out on every device and browser, including this one."""
        user = _user(account)
        acct.sign_out_everywhere(user)
        forget_account(user)

    @app.post("/v1/auth/password-reset/confirm", response_model=models.Message,
              responses={400: {"description": "Invalid link or password rule"}})
    def password_reset_confirm(body: ResetConfirmBody, _l: None = Depends(ratelimit.limit("verify"))) -> Dict[str, Any]:
        """Set a new password with the token from the reset link; signs the account out everywhere."""
        from api.hsf_sso import refuse_passwords

        refuse_passwords()
        acct.confirm_password_reset(body.token, body.new_password)
        return {"message": "Password updated. You've been signed out on all devices; sign in with the new password."}

    @app.post("/v1/me/password", response_model=models.TokenPair,
              responses={400: {"description": "Wrong current password or password rule"}, 401: {"description": "Not signed in"}})
    def change_password(body: PasswordChangeBody, request: Request,
                        account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        """Change the password. Every other session (web and app) is signed out; this
        device gets a new token pair."""
        from api.hsf_sso import refuse_passwords

        refuse_passwords()  # the password lives on accounts.hsfinest.com now
        ratelimit.check("login", ratelimit.client_ip(request))
        acct.change_password(_fresh_account(account), body.current_password, body.new_password)
        forget_account(_user(account))
        return _token_pair(_user(account), _settings(request), None)

    @app.get("/v1/me/export", responses={**_AUTH, 429: {"description": "Too many exports"}},
             summary="Download your data")
    def export_me(account: Dict[str, Any] = Depends(current_account)) -> JSONResponse:
        """Your account, watchlists, alerts and alert rules (with recent alert events), journal,
        email settings, devices and saved scans, as one JSON file. No passwords, tokens or
        paper-trading keys. Sections that couldn't be read are null and listed in `unavailable`."""
        from api.export import build_export

        user = _user(account)
        ratelimit.check("export", user)
        body = json_safe(build_export(user, _me_out(account)))
        day = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
        return JSONResponse(body, headers={"Content-Disposition": f'attachment; filename="hsf-data-{day}.json"',
                                           "Cache-Control": "no-store"})

    @app.get("/v1/me/email-preferences", response_model=models.EmailPrefs, responses=_AUTH)
    def email_prefs(account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        return acct.get_email_prefs(_user(account))

    @app.patch("/v1/me/email-preferences", response_model=models.EmailPrefs, responses=_AUTH)
    def email_prefs_update(body: EmailPrefsUpdate, account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        return acct.set_email_prefs(_user(account), body.model_dump(exclude_none=True))

    @app.post("/v1/billing/checkout", response_model=models.BillingLink,
              responses={**_AUTH, 403: {"description": "Verify your email first"},
                         502: {"description": "Billing service unavailable"},
                         503: {"description": "Email verification can't be confirmed right now; try again"}})
    def billing_checkout(body: CheckoutBody, account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        """Stripe checkout for Pro or Premium (monthly or yearly when enabled). Existing
        subscribers get Stripe's plan-change screen instead (mode=portal). Open the URL in a browser.
        Once the Terms of Service are published, starting a checkout records that the account
        accepted them (see GET /v1/legal/status)."""
        from api import legal

        out = acct.checkout_url(_user(account), body.plan, body.interval)
        if out.get("mode") != "portal":
            legal.record_checkout(_user(account), out.get("url") or "", body.plan)
            from services.checkout_followup import record_start

            record_start(_user(account), body.plan, body.interval, "checkout")
        return out

    @app.post("/v1/billing/portal", response_model=models.BillingLink,
              responses={**_AUTH, 404: {"description": "No subscription yet"}, 502: {"description": "Billing service unavailable"}})
    def billing_portal(body: PortalBody, account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        """Stripe Customer Portal: payment method, invoices, plan, cancellation (flow=cancel)."""
        return acct.portal_url(_user(account), body.flow)

    @app.get("/v1/billing/status", response_model=models.BillingStatus, responses=_AUTH)
    def billing_status(account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        """The account's last confirmed billing status. Does not contact Stripe."""
        from api.billing import status_for_account

        return status_for_account(_user(account))

    @app.post("/v1/billing/checkout/cancel", response_model=models.Message, responses={**_AUTH, 409: {"description": "Payment processing"}})
    def billing_checkout_cancel(account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        """Expire only this account's unfinished checkout, without canceling a subscription."""
        from api.billing import cancel_checkout

        ratelimit.check("billing_sync", _user(account))
        return cancel_checkout(_user(account))

    @app.post("/v1/billing/sync", response_model=models.BillingStatus,
              responses={**_AUTH, 409: {"description": "Subscription configuration needs review"},
                         429: {"description": "Too many refreshes"}, 502: {"description": "Billing unavailable"}})
    def billing_sync(account: Dict[str, Any] = Depends(current_account)) -> Dict[str, Any]:
        """Refresh the signed-in account from its Stripe customer. Does not create or change a subscription."""
        from api.billing import sync_account

        ratelimit.check("billing_sync", _user(account))
        return sync_account(_user(account))


class DeleteAccountBody(BaseModel):
    password: str = Field(min_length=1, max_length=256)
    confirm: Literal["DELETE"] = Field(description='Type "DELETE": the user confirmed permanent deletion')


def register_delete(app: FastAPI) -> None:
    @app.delete("/v1/me", status_code=204, summary="Delete your account",
                responses={**_AUTH, 400: {"description": "Wrong password"},
                           409: {"description": "Cancel your paid subscription first (or admin account)"},
                           422: {"description": 'confirm must be "DELETE"'}, 429: {"description": "Too many attempts"}})
    def delete_me(body: DeleteAccountBody, account: Dict[str, Any] = Depends(current_account)) -> None:
        """Permanently deletes your account and its data (watchlists, alerts, journal, paper keys,
        settings, saved scans, sessions, devices). Refused while a paid subscription is active:
        cancel it first via POST /v1/billing/portal {"flow": "cancel"}. Can't be undone."""
        ratelimit.check("delete_account", _user(account))
        acct.delete_account(_fresh_account(account), body.password)
        forget_account(_user(account))
