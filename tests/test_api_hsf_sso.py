"""Sign in with HS Finest (POST /v1/auth/hsf and /v1/auth/hsf/signup).

accounts.hsfinest.com (Supabase's OAuth server) is faked at the HTTP boundary (requests in
api.hsf_sso) and the account links (db.hsf_links) live in memory, so these tests check the API's
rules: who gets signed in, linked, created or refused.
"""
import os
import unittest
from unittest import mock

from tests.test_api_account import AccountApiTestCase
from tests.test_api_v1 import DEPS

CALLBACK = "https://app.example.com/login/hsf"
ENV = {"HSF_ACCOUNTS_SUPABASE_URL": "https://proj.supabase.co", "HSF_ACCOUNTS_ANON_KEY": "sb_publishable_x",
       "HSF_OAUTH_CLIENT_ID": "scanner-client", "HSF_OAUTH_CLIENT_SECRET": "scanner-secret",
       "HSF_OAUTH_REDIRECT_URIS": CALLBACK}
VERIFIER = "v" * 64


class _Res:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def json(self):
        return self._body


@unittest.skipUnless(DEPS, "needs fastapi, httpx, PyJWT and bcrypt")
class HsfSsoTestCase(AccountApiTestCase):
    def setUp(self):
        super().setUp()
        mock.patch.dict(os.environ, ENV).start()
        self.codes = {}          # code -> identity returned by userinfo
        self.links = {}          # username -> hsf user id
        self.token_calls = []
        self.welcomed, self.trials, self.signups = [], [], []
        for target, fn in (
            ("requests.post", self._token),
            ("requests.get", self._userinfo),
            ("db.hsf_links.username_for", lambda sub: next((u for u, s in self.links.items() if s == sub), None)),
            ("db.hsf_links.linked_id", lambda u: self.links.get(u)),
            ("db.hsf_links.link", self._link),
            ("db.hsf_links.mark_email_verified", lambda u: self.verified.add(u)),
            ("api.referrals.start_new_trial", lambda e: self.trials.append(e) or None),
            ("api.legal.record_signup", lambda e: self.signups.append(e) or 1),
            ("services.lifecycle_emails.send_welcome", lambda e: self.welcomed.append(e) or True),
        ):
            mock.patch(target, side_effect=fn).start()

    # fake accounts.hsfinest.com ------------------------------------------------------------------
    def _token(self, url, auth=None, data=None, headers=None, timeout=None):
        self.token_calls.append({"url": url, "auth": auth, "data": data, "headers": headers})
        ident = self.codes.pop(data.get("code"), None)
        if ident is None or data.get("code_verifier") != VERIFIER:
            return _Res(400, {"error": "invalid_grant"})
        return _Res(200, {"access_token": f"at-{ident['sub']}", "token_type": "bearer"})

    def _userinfo(self, url, headers=None, timeout=None):
        sub = (headers or {}).get("Authorization", "")[len("Bearer at-"):]
        ident = self.issued.get(sub)
        return _Res(200, ident) if ident else _Res(401, {})

    def _link(self, username, sub):
        if username in self.links:
            return False
        self.links[username] = sub
        return True

    def code_for(self, sub, email, verified=True):
        self.issued = getattr(self, "issued", {})
        ident = {"sub": sub, "email": email, **({"email_verified": True} if verified else {})}
        self.issued[sub] = ident
        code = f"code-{sub}-{len(self.codes)}"
        self.codes[code] = ident
        return code

    def finish(self, code, **over):
        body = {"code": code, "code_verifier": VERIFIER, "redirect_uri": CALLBACK, "client": "web", **over}
        return self.client.post("/v1/auth/hsf", json=body)


class SignInTests(HsfSsoTestCase):
    def test_existing_account_with_confirmed_email_is_linked_and_signed_in(self):
        r = self.finish(self.code_for("hsf-1", "Pro@Example.com"))
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(body["status"], "signed_in")
        self.assertEqual(self.links, {"pro@example.com": "hsf-1"})
        self.assertIn("pro@example.com", self.verified)
        me = self.client.get("/v1/me", headers=self.auth(body["access_token"]))
        self.assertEqual(me.json()["email"], "pro@example.com")
        # the swap is server to server, with the client secret and PKCE
        call = self.token_calls[0]
        self.assertEqual(call["url"], "https://proj.supabase.co/auth/v1/oauth/token")
        self.assertEqual(call["auth"], ("scanner-client", "scanner-secret"))
        self.assertEqual(call["data"]["code_verifier"], VERIFIER)
        self.assertEqual(call["headers"]["apikey"], "sb_publishable_x")

    def test_linked_account_signs_in_even_after_email_change(self):
        self.links["pro@example.com"] = "hsf-1"
        r = self.finish(self.code_for("hsf-1", "new-address@example.com", verified=False))
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["email"], "pro@example.com")

    def test_unconfirmed_email_cannot_claim_an_account(self):
        r = self.finish(self.code_for("hsf-evil", "pro@example.com", verified=False))
        self.assertEqual(r.status_code, 403)
        self.assertIn("Confirm your email", r.json()["detail"])
        self.assertEqual(self.links, {})

    def test_account_linked_to_another_hs_finest_account_is_refused(self):
        self.links["pro@example.com"] = "hsf-other"
        r = self.finish(self.code_for("hsf-1", "pro@example.com"))
        self.assertEqual(r.status_code, 409)
        self.assertEqual(self.links, {"pro@example.com": "hsf-other"})

    def test_turned_off_account_is_refused(self):
        r = self.finish(self.code_for("hsf-2", "off@example.com"))
        self.assertEqual(r.status_code, 403)

    def test_bad_or_reused_code(self):
        code = self.code_for("hsf-1", "pro@example.com")
        self.assertEqual(self.finish(code, code_verifier="w" * 64).status_code, 400)  # wrong verifier burns it
        self.assertEqual(self.finish(code).status_code, 400)

    def test_unexpected_callback_url_is_refused(self):
        r = self.finish(self.code_for("hsf-1", "pro@example.com"), redirect_uri="https://evil.example/cb")
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.token_calls, [])

    def test_not_configured(self):
        with mock.patch.dict(os.environ, {"HSF_OAUTH_CLIENT_ID": ""}):
            self.assertEqual(self.finish(self.code_for("hsf-1", "pro@example.com")).status_code, 503)

    def test_public_client_sends_client_id_and_no_secret(self):
        with mock.patch.dict(os.environ, {"HSF_OAUTH_CLIENT_SECRET": ""}):
            r = self.finish(self.code_for("hsf-1", "pro@example.com"))
        self.assertEqual(r.status_code, 200, r.text)
        call = self.token_calls[0]
        self.assertIsNone(call["auth"])
        self.assertEqual(call["data"]["client_id"], "scanner-client")
        self.assertEqual(call["data"]["code_verifier"], VERIFIER)


class SignUpTests(HsfSsoTestCase):
    def ticket(self, sub="hsf-new", email="new@example.com"):
        r = self.finish(self.code_for(sub, email))
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["status"], "needs_signup")
        self.assertNotIn("access_token", r.json())
        return r.json()["signup_ticket"]

    def test_new_person_gets_an_account_after_the_agreement(self):
        ticket = self.ticket()
        self.assertEqual(self.created, [])  # nothing until they agree
        r = self.client.post("/v1/auth/hsf/signup", json={"signup_ticket": ticket, "accept_terms": True, "client": "web"})
        self.assertEqual(r.status_code, 201, r.text)
        self.assertEqual([c["email"] for c in self.created], ["new@example.com"])
        self.assertEqual(self.created[0]["tier"], "basic")
        self.assertEqual(self.links, {"new@example.com": "hsf-new"})
        self.assertIn("new@example.com", self.verified)
        self.assertEqual(self.trials, ["new@example.com"])
        self.assertEqual(self.signups, ["new@example.com"])
        self.assertEqual(self.welcomed, ["new@example.com"])
        me = self.client.get("/v1/me", headers=self.auth(r.json()["access_token"]))
        self.assertEqual(me.json()["email"], "new@example.com")
        # next time they sign in with HS Finest, they're simply signed in
        again = self.finish(self.code_for("hsf-new", "new@example.com"))
        self.assertEqual(again.json()["status"], "signed_in")

    def test_agreement_is_required(self):
        r = self.client.post("/v1/auth/hsf/signup", json={"signup_ticket": self.ticket(), "accept_terms": False})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.created, [])

    def test_forged_or_expired_ticket_is_refused(self):
        import jwt

        forged = jwt.encode({"typ": "hsf_signup", "sub": "x", "email": "x@example.com", "exp": 9999999999, "iss": "hsf-api"},
                            "wrong-secret-" + "y" * 40, algorithm="HS256")
        r = self.client.post("/v1/auth/hsf/signup", json={"signup_ticket": forged, "accept_terms": True})
        self.assertEqual(r.status_code, 400)
        with mock.patch("api.hsf_sso.time.time", return_value=0):
            old = self.ticket(sub="hsf-old", email="old@example.com")
        r = self.client.post("/v1/auth/hsf/signup", json={"signup_ticket": old, "accept_terms": True})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.created, [])

    def test_an_access_token_is_not_a_signup_ticket(self):
        with mock.patch.dict(os.environ, {"HSF_ALLOW_PASSWORDS": "1"}):  # old passwords are off with HS Finest set up
            pair = self.login().json()
        r = self.client.post("/v1/auth/hsf/signup", json={"signup_ticket": pair["access_token"], "accept_terms": True})
        self.assertEqual(r.status_code, 400)

    def test_ticket_cannot_create_twice(self):
        ticket = self.ticket()
        self.assertEqual(self.client.post("/v1/auth/hsf/signup", json={"signup_ticket": ticket, "accept_terms": True}).status_code, 201)
        self.assertEqual(self.client.post("/v1/auth/hsf/signup", json={"signup_ticket": ticket, "accept_terms": True}).status_code, 409)
        self.assertEqual(len(self.created), 1)
