"""Sign in with HS Finest: the shared account at accounts.hsfinest.com (Supabase Auth's OAuth 2.1
server, the same account as FirstKnock and TollGuard).

The website sends the person to accounts.hsfinest.com and gets back a one-time code. The API swaps
the code for the person's identity itself, server to server (it never trusts an identity handed
to it), then:

- HS Finest account already linked to an HSF account: sign in.
- An HSF account with the same email, not linked yet: HSF emails a code to that address and links
  only once it's typed in (it doesn't rely on accounts.hsfinest.com's "email confirmed" alone).
- No HSF account: a short-lived signup ticket; after the usage agreement, the account is created.

Environment (API service):
  HSF_ACCOUNTS_SUPABASE_URL   https://<project>.supabase.co
  HSF_ACCOUNTS_ANON_KEY       the project's publishable/anon key (sent as `apikey`)
  HSF_OAUTH_CLIENT_ID         Stock Scanner's OAuth client
  HSF_OAUTH_CLIENT_SECRET     its secret, for a confidential client (leave unset for a public one)
  HSF_OAUTH_REDIRECT_URIS     comma-separated callback URLs the website may use
"""
from __future__ import annotations

import os
import secrets
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import jwt

TICKET_TTL_S = 15 * 60
_TIMEOUT_S = 15


class HsfSignInError(Exception):
    """A user-facing reason the HS Finest sign-in didn't go through."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Identity:
    user_id: str
    email: str
    email_verified: bool


@dataclass(frozen=True)
class Config:
    supabase_url: str
    anon_key: str
    client_id: str
    client_secret: str
    redirect_uris: Tuple[str, ...]


def config() -> Optional[Config]:
    url = os.getenv("HSF_ACCOUNTS_SUPABASE_URL", "").strip().rstrip("/")
    cid = os.getenv("HSF_OAUTH_CLIENT_ID", "").strip()
    secret = os.getenv("HSF_OAUTH_CLIENT_SECRET", "").strip()
    uris = tuple(u.strip() for u in os.getenv("HSF_OAUTH_REDIRECT_URIS", "").split(",") if u.strip())
    if not (url.startswith("https://") and cid and uris):
        return None
    return Config(url, os.getenv("HSF_ACCOUNTS_ANON_KEY", "").strip(), cid, secret, uris)


PASSWORDS_RETIRED = ("Stock Scanner now signs in with HS Finest. Use \u201cSign in with HS Finest\u201d with the same "
                     "email: your watchlists, alerts and plan come with you.")


def passwords_retired() -> bool:
    """With HS Finest sign-in set up, Stock Scanner's own passwords (and emailed links) are switched off: one
    account for every HS Finest app. HSF_ALLOW_PASSWORDS=1 turns them back on (an emergency switch, say if
    accounts.hsfinest.com is down)."""
    return config() is not None and os.getenv("HSF_ALLOW_PASSWORDS", "").strip().lower() not in ("1", "true", "yes")


def refuse_passwords() -> None:
    """Raise 403 for the old password routes once they're retired."""
    if passwords_retired():
        from fastapi import HTTPException

        raise HTTPException(403, PASSWORDS_RETIRED)


# ---- talking to accounts.hsfinest.com ------------------------------------------------------------
def _headers(cfg: Config, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    h = {"Accept": "application/json", **(extra or {})}
    if cfg.anon_key:
        h["apikey"] = cfg.anon_key
    return h


def identify(code: str, code_verifier: str, redirect_uri: str) -> Identity:
    """Swap the one-time code for an access token and read who it is. PKCE always; plus the client
    secret (client_secret_basic) when Stock Scanner is registered as a confidential client. A public
    client sends only its client_id: the code is bound to the PKCE verifier and to the exact
    registered callback URL, so it's useless to anyone else."""
    import requests  # loaded only when used: some deployments (billing-only) don't install it

    cfg = config()
    if cfg is None:
        raise HsfSignInError("Sign in with HS Finest isn't available right now.", 503)
    if redirect_uri not in cfg.redirect_uris:
        raise HsfSignInError("This sign-in came back to an unexpected address. Start again.")
    try:
        form = {"grant_type": "authorization_code", "code": code, "redirect_uri": redirect_uri,
                "code_verifier": code_verifier}
        if cfg.client_secret:
            res = requests.post(f"{cfg.supabase_url}/auth/v1/oauth/token", auth=(cfg.client_id, cfg.client_secret),
                                headers=_headers(cfg), timeout=_TIMEOUT_S, data=form)
        else:
            res = requests.post(f"{cfg.supabase_url}/auth/v1/oauth/token", headers=_headers(cfg),
                                timeout=_TIMEOUT_S, data={**form, "client_id": cfg.client_id})
    except requests.RequestException as e:
        raise HsfSignInError("Couldn't reach HS Finest accounts. Try again.", 502) from e
    if res.status_code != 200:
        raise HsfSignInError("That sign-in has expired or was already used. Start again.")
    access = (res.json() or {}).get("access_token")
    if not access:
        raise HsfSignInError("HS Finest accounts didn't finish the sign-in. Start again.", 502)
    try:
        info = requests.get(f"{cfg.supabase_url}/auth/v1/oauth/userinfo", timeout=_TIMEOUT_S,
                            headers=_headers(cfg, {"Authorization": f"Bearer {access}"}))
    except requests.RequestException as e:
        raise HsfSignInError("Couldn't reach HS Finest accounts. Try again.", 502) from e
    data = info.json() if info.status_code == 200 else {}
    user_id, email = str(data.get("sub") or ""), str(data.get("email") or "").strip().lower()
    if not user_id or "@" not in email:
        raise HsfSignInError("HS Finest accounts didn't share an email address for this account.", 502)
    return Identity(user_id, email, data.get("email_verified") is True)


# ---- matching to an HSF account ------------------------------------------------------------------
SIGNED_IN, CONFIRM, SIGNUP = "signed_in", "confirm_email", "needs_signup"
CONNECT_TTL_S = 15 * 60


def match(identity: Identity) -> Tuple[str, Optional[str]]:
    """(SIGNED_IN, username) for an HS Finest account already linked to an HSF account; (CONFIRM, username)
    when an HSF account with the same email exists but isn't linked yet; (SIGNUP, None) when there's none.

    CONFIRM never links by itself. accounts.hsfinest.com's "email confirmed" is only as good as its settings
    (Supabase marks every sign-up confirmed while "Confirm email" is off), so before an HS Finest account can
    open someone's existing HSF account, HSF proves the inbox itself: start_connect emails a code."""
    from api import store
    from db import hsf_links

    linked = hsf_links.username_for(identity.user_id)
    if linked:
        return SIGNED_IN, linked
    if not identity.email_verified:
        raise HsfSignInError("Confirm your email address for your HS Finest account first (check your inbox), then sign in again.", 403)
    account = store.get_account(identity.email)
    if account is None:
        return SIGNUP, None
    if account.get("is_active") is False:
        raise HsfSignInError("This account is turned off. Contact support.", 403)
    username = str(account["username"]).strip().lower()
    other = hsf_links.linked_id(username)
    if other and other != identity.user_id:
        raise HsfSignInError("This HSF account is already connected to a different HS Finest account.", 409)
    return CONFIRM, username


# ---- connecting an existing HSF account: a code emailed by HSF itself ----------------------------
def start_connect(identity: Identity, username: str, settings) -> str:
    """Email a one-time code to the HSF account's address and answer a connect ticket (signed, 15 minutes)
    that names the account and the HS Finest user, for POST /v1/auth/hsf/connect."""
    from db import hsf_connect_codes
    from ui.email_utils import send_hsf_connect_code_email

    try:
        code = hsf_connect_codes.create_code(username, identity.user_id)
    except RuntimeError as e:
        raise HsfSignInError("The database is unavailable. Try again shortly.", 503) from e
    if code is None:
        raise HsfSignInError("We've already sent several codes to this address in the last hour. Use the newest one, "
                             "or try again later.", 429)
    if not send_hsf_connect_code_email(username, code, hsf_connect_codes.TTL_MINUTES):
        raise HsfSignInError("Couldn't send the confirmation code right now. Try again shortly.", 503)
    now = int(time.time())
    return jwt.encode({"typ": "hsf_connect", "sub": identity.user_id, "email": identity.email, "usr": username,
                       "iat": now, "exp": now + CONNECT_TTL_S, "iss": settings.issuer}, settings.jwt_secret, algorithm="HS256")


def finish_connect(ticket: str, code: str, settings) -> str:
    """Check the emailed code, then link the HS Finest user to the HSF account. Answers the username.
    A wrong code can be retried (400); an expired ticket or a code that's used up can't (410)."""
    from db import hsf_connect_codes, hsf_links

    restart = "This confirmation has expired. Sign in with HS Finest again for a new code."
    try:
        claims = jwt.decode(ticket, settings.jwt_secret, algorithms=["HS256"], issuer=settings.issuer,
                            options={"require": ["exp", "sub", "usr", "iss"]})
    except jwt.PyJWTError as e:
        raise HsfSignInError(restart, 410) from e
    if claims.get("typ") != "hsf_connect":
        raise HsfSignInError(restart, 410)
    user_id, username = str(claims["sub"]), str(claims["usr"]).strip().lower()
    try:
        result = hsf_connect_codes.check_code(username, user_id, code)
    except RuntimeError as e:
        raise HsfSignInError("The database is unavailable. Try again shortly.", 503) from e
    if result == hsf_connect_codes.WRONG:
        raise HsfSignInError("That code isn't right. Check the newest email from HSFinest.com and try again.", 400)
    if result != hsf_connect_codes.OK:
        raise HsfSignInError(restart, 410)
    if not hsf_links.link(username, user_id) and hsf_links.linked_id(username) != user_id:
        raise HsfSignInError("This HSF account is already connected to a different HS Finest account.", 409)
    hsf_links.mark_email_verified(username)
    return username


# ---- new accounts --------------------------------------------------------------------------------
def signup_ticket(identity: Identity, settings) -> str:
    now = int(time.time())
    return jwt.encode({"typ": "hsf_signup", "sub": identity.user_id, "email": identity.email, "iat": now,
                       "exp": now + TICKET_TTL_S, "iss": settings.issuer}, settings.jwt_secret, algorithm="HS256")


def read_ticket(ticket: str, settings) -> Identity:
    try:
        claims = jwt.decode(ticket, settings.jwt_secret, algorithms=["HS256"], issuer=settings.issuer,
                            options={"require": ["exp", "sub", "email", "iss"]})
    except jwt.PyJWTError as e:
        raise HsfSignInError("This sign-up has expired. Sign in with HS Finest again.") from e
    if claims.get("typ") != "hsf_signup":
        raise HsfSignInError("This sign-up has expired. Sign in with HS Finest again.")
    return Identity(str(claims["sub"]), str(claims["email"]).strip().lower(), True)


def create_account(identity: Identity) -> Dict[str, Any]:
    """A Starter account for someone who signed in with HS Finest; the email counts as confirmed.
    Returns {"email", "trial_ends"}. Has no usable password: they sign in with HS Finest."""
    from api import account as acct
    from api import referrals
    from db import hsf_links, users

    if hsf_links.username_for(identity.user_id):
        raise HsfSignInError("This HS Finest account already has an HSF account. Sign in with HS Finest.", 409)
    if users.get_user_by_username(identity.email) is not None:
        raise HsfSignInError("An HSF account with this email already exists. Sign in with HS Finest again to connect it.", 409)
    try:
        name = acct._free_name(acct._name_from_email(identity.email))
        users.create_user_account(email=identity.email, password_hash=acct._hash_password(secrets.token_urlsafe(32)),
                                  tier="basic", full_name=name)
    except ValueError as e:
        raise HsfSignInError("An HSF account with this email already exists.", 409) from e
    except RuntimeError as e:
        raise HsfSignInError("The database is unavailable. Try again shortly.", 503) from e
    if not hsf_links.link(identity.email, identity.user_id):
        raise HsfSignInError("This HSF account is already connected to a different HS Finest account.", 409)
    hsf_links.mark_email_verified(identity.email)
    trial = referrals.start_new_trial(identity.email)
    return {"email": identity.email, "trial_ends": trial}
