#!/usr/bin/env python3
"""Sign a test account in with HS Finest, without a browser, for the live checks.

Stock Scanner signs in only with HS Finest (accounts.hsfinest.com, Supabase Auth's OAuth 2.1 server).
The live checks do what the HS Finest sign-in page does for a person, over plain HTTP:

1. Ask the website where "Sign in with HS Finest" goes (GET /api/auth/hsf/start). That answers the
   accounts project URL, Stock Scanner's client id and the registered callback URL, so nothing here
   is hard-coded.
2. Sign in to HS Finest with the test account's email and password
   (POST <accounts>/auth/v1/token?grant_type=password, with the accounts project's public anon key).
3. Open the authorization request with that session and approve it, as the consent page would
   (GET /auth/v1/oauth/authorize, GET + POST /auth/v1/oauth/authorizations/<id>[/consent]).
   That answers the callback URL with the one-time code.
4. Hand the code to Stock Scanner: the API (POST /v1/auth/hsf, with our own PKCE verifier) or the
   website (POST /api/auth/hsf, with the website's state cookie) - that part is the caller's.

A captcha or an emailed code on the HS Finest side can't be done by a script: the error says so.

The anon key is public (it ships in accounts.hsfinest.com's own pages). HSF_ACCOUNTS_ANON_KEY sets it;
otherwise it's read from accounts.hsfinest.com. `python scripts/hsf_signin.py --anon-key` prints it
(for a workflow step that masks it and passes it on).

Nothing here prints an email, password, token or code.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import sys
from typing import Dict, Optional, Tuple
from urllib.parse import parse_qs, urlencode, urljoin, urlparse, urlunparse

import httpx

ACCOUNTS_SITE = os.environ.get("HSF_ACCOUNTS_SITE", "https://accounts.hsfinest.com")
DEFAULT_WEB = os.environ.get("HSF_WEB_FOR_SIGNIN", "https://app.hsfinest.com")
_TIMEOUT = 30.0


class HsfSignInFailed(Exception):
    """A step of the HS Finest sign-in didn't work; the message names the step (no secrets)."""


def _err(res: httpx.Response) -> str:
    """Status plus Supabase's error code, never the body itself."""
    code = ""
    try:
        d = res.json()
        if isinstance(d, dict):
            code = str(d.get("error_code") or d.get("error") or d.get("code") or "")[:60]
    except ValueError:
        pass
    return f"HTTP {res.status_code}{' ' + code if code else ''}"


# ---- the accounts project's public anon key -----------------------------------------------------
_PUBLISHABLE = re.compile(r"sb_publishable_[A-Za-z0-9_\-]{16,}")
_JWT = re.compile(r"eyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}")


def _jwt_claims(token: str) -> Dict:
    try:
        part = token.split(".")[1]
        return json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
    except Exception:
        return {}


def _find_key(text: str, project_ref: str) -> Optional[str]:
    m = _PUBLISHABLE.search(text)
    if m:
        return m.group(0)
    for tok in _JWT.findall(text):
        c = _jwt_claims(tok)
        if c.get("role") == "anon" and (not project_ref or c.get("ref") == project_ref):
            return tok
    return None


def anon_key(http: httpx.Client, supabase_url: str = "") -> str:
    key = os.environ.get("HSF_ACCOUNTS_ANON_KEY", "").strip()
    if key:
        return key
    ref = urlparse(supabase_url).hostname.split(".")[0] if supabase_url else ""
    seen = set()
    for path in ("/", "/login", "/sign-in", "/signin"):
        try:
            page = http.get(urljoin(ACCOUNTS_SITE, path), follow_redirects=True)
        except httpx.HTTPError:
            continue
        if page.status_code != 200:
            continue
        found = _find_key(page.text, ref)
        if found:
            return found
        for src in re.findall(r"""<script[^>]+src=["']([^"']+\.js[^"']*)["']""", page.text):
            url = urljoin(str(page.url), src)
            if url in seen:
                continue
            seen.add(url)
            try:
                js = http.get(url)
            except httpx.HTTPError:
                continue
            found = _find_key(js.text, ref) if js.status_code == 200 else None
            if found:
                return found
    raise HsfSignInFailed("couldn't find the HS Finest accounts anon key (set HSF_ACCOUNTS_ANON_KEY)")


# ---- the steps ---------------------------------------------------------------------------------
def pkce() -> Tuple[str, str]:
    verifier = base64.urlsafe_b64encode(secrets.token_bytes(48)).rstrip(b"=").decode()
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    return verifier, challenge


def authorize_url_from_web(http: httpx.Client, web_base: str = DEFAULT_WEB) -> str:
    """Where the website's "Sign in with HS Finest" sends a browser (accounts URL, client id, callback)."""
    r = http.get(web_base.rstrip("/") + "/api/auth/hsf/start?next=/today", follow_redirects=False)
    loc = r.headers.get("location", "")
    if r.status_code not in (302, 303, 307) or "/auth/v1/oauth/authorize" not in loc:
        raise HsfSignInFailed(f"website /api/auth/hsf/start didn't send to HS Finest (HTTP {r.status_code})")
    return loc


def with_pkce(authorize_url: str, challenge: str, state: str) -> str:
    """The same authorization request with our own PKCE challenge and state."""
    u = urlparse(authorize_url)
    q = {k: v[0] for k, v in parse_qs(u.query).items()}
    q.update(code_challenge=challenge, code_challenge_method="S256", state=state)
    return urlunparse(u._replace(query=urlencode(q)))


def supabase_session(http: httpx.Client, supabase_url: str, key: str, email: str, password: str) -> str:
    token = password_grant(http, supabase_url, key, email, password).get("access_token")
    if not token:
        raise HsfSignInFailed("HS Finest password sign-in answered no session (an extra step such as MFA?)")
    return token


def password_grant(http: httpx.Client, supabase_url: str, key: str, email: str, password: str) -> Dict:
    """HS Finest's own sign-in: the session JSON (access_token, user {id, email, email_confirmed_at})."""
    r = http.post(f"{supabase_url}/auth/v1/token?grant_type=password", json={"email": email, "password": password},
                  headers={"apikey": key, "Content-Type": "application/json"})
    if r.status_code != 200:
        why = _err(r)
        hint = ""
        if "captcha" in why.lower():
            hint = " - HS Finest asks for a captcha; a script can't sign in"
        elif "email_not_confirmed" in why:
            hint = " - the HS Finest account's email isn't confirmed"
        elif "invalid_credentials" in why:
            hint = " - email/password don't match an HS Finest account"
        raise HsfSignInFailed(f"HS Finest password sign-in: {why}{hint}")
    return r.json() or {}


def hs_finest_user(email: str, password: str, web_base: str = DEFAULT_WEB) -> Dict:
    """The HS Finest user (id, email, email_confirmed_at) for this email + password."""
    with httpx.Client(timeout=_TIMEOUT) as http:
        u = urlparse(authorize_url_from_web(http, web_base))
        sb = f"{u.scheme}://{u.netloc}"
        return password_grant(http, sb, anon_key(http, sb), email, password).get("user") or {}


def approve(http: httpx.Client, authorize_url: str, key: str, access: str) -> Dict[str, str]:
    """Open the authorization request as the signed-in HS Finest user and approve it.
    Answers the callback URL's query (code, state) as a dict."""
    sb = f"{urlparse(authorize_url).scheme}://{urlparse(authorize_url).netloc}"
    h = {"apikey": key, "Authorization": f"Bearer {access}", "Accept": "application/json"}
    r = http.get(authorize_url, headers=h, follow_redirects=False)
    loc = r.headers.get("location", "")
    q = parse_qs(urlparse(loc).query) if loc else {}
    if "code" in q:  # already approved before: straight back to the callback
        return {k: v[0] for k, v in q.items()}
    auth_id = (q.get("authorization_id") or [""])[0]
    if not auth_id:
        try:
            auth_id = str((r.json() or {}).get("authorization_id") or "")
        except ValueError:
            auth_id = ""
    if not auth_id:
        raise HsfSignInFailed(f"HS Finest authorize step gave no authorization id ({_err(r)})")
    d = http.get(f"{sb}/auth/v1/oauth/authorizations/{auth_id}", headers=h)
    if d.status_code != 200:
        raise HsfSignInFailed(f"HS Finest authorization details: {_err(d)}")
    redirect = str((d.json() or {}).get("redirect_url") or "")
    if not redirect:
        c = http.post(f"{sb}/auth/v1/oauth/authorizations/{auth_id}/consent", headers=h, json={"action": "approve"})
        if c.status_code not in (200, 201):
            raise HsfSignInFailed(f"HS Finest consent: {_err(c)}")
        redirect = str((c.json() or {}).get("redirect_url") or "")
    out = {k: v[0] for k, v in parse_qs(urlparse(redirect).query).items()}
    if "code" not in out:
        raise HsfSignInFailed(f"HS Finest consent didn't answer a code ({out.get('error', 'no redirect')})")
    return out


def api_sign_in(api_base: str, email: str, password: str, *, web_base: str = DEFAULT_WEB, client: str = "acceptance",
                http: Optional[httpx.Client] = None) -> Tuple[httpx.Response, Dict]:
    """The whole thing against the API: answers (POST /v1/auth/hsf response, its JSON or {})."""
    own = http is None
    http = http or httpx.Client(timeout=_TIMEOUT)
    try:
        base = authorize_url_from_web(http, web_base)
        u = urlparse(base)
        sb = f"{u.scheme}://{u.netloc}"
        redirect_uri = parse_qs(u.query)["redirect_uri"][0]
        key = anon_key(http, sb)
        verifier, challenge = pkce()
        access = supabase_session(http, sb, key, email, password)
        q = approve(http, with_pkce(base, challenge, secrets.token_urlsafe(24)), key, access)
        r = http.post(api_base.rstrip("/") + "/v1/auth/hsf", json={"code": q["code"], "code_verifier": verifier,
                                                                    "redirect_uri": redirect_uri, "client": client})
        try:
            data = r.json() if r.status_code == 200 else {}
        except ValueError:
            data = {}
        return r, data
    finally:
        if own:
            http.close()


if __name__ == "__main__":
    if sys.argv[1:] == ["--anon-key"]:
        with httpx.Client(timeout=_TIMEOUT) as c:
            loc = authorize_url_from_web(c)
            u = urlparse(loc)
            print(anon_key(c, f"{u.scheme}://{u.netloc}"))
        sys.exit(0)
    print(__doc__)
    sys.exit(2)
