"""Sign in with HS Finest (POST /v1/auth/hsf, /v1/auth/hsf/connect and /v1/auth/hsf/signup).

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
        self.mailed = []         # (to, code) for every connect code HSF emailed
        self.connect_codes = {}  # username -> {"sub", "code", "attempts", "live"}
        self.mail_works = True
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
            ("db.hsf_connect_codes.create_code", self._create_code),
            ("db.hsf_connect_codes.check_code", self._check_code),
            ("ui.email_utils.send_hsf_connect_code_email", self._mail_code),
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

    # fake db.hsf_connect_codes (the same rules: one live code per account, 5 tries) and the mailer
    def _create_code(self, username, sub):
        code = f"{100000 + len(self.mailed) * 7919:06d}"[-6:]
        self.connect_codes[username] = {"sub": sub, "code": code, "attempts": 0, "live": True}
        return code

    def _check_code(self, username, sub, code):
        row = self.connect_codes.get(username)
        if not row or not row["live"] or row["sub"] != sub:
            return "gone"
        if code == row["code"]:
            row["live"] = False
            return "ok"
        row["attempts"] += 1
        row["live"] = row["attempts"] < 5
        return "wrong" if row["live"] else "gone"

    def _mail_code(self, to, code, ttl):
        if self.mail_works:
            self.mailed.append((to, code))
        return self.mail_works

    def connect(self, ticket, code, **over):
        return self.client.post("/v1/auth/hsf/connect", json={"connect_ticket": ticket, "code": code, "client": "web", **over})

    def confirm(self, sub="hsf-1", email="Pro@Example.com"):
        """Sign in with HS Finest as an existing, unlinked account: answers (connect_ticket, emailed code)."""
        r = self.finish(self.code_for(sub, email))
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["status"], "confirm_email")
        self.assertNotIn("access_token", r.json())
        return r.json()["connect_ticket"], self.mailed[-1][1]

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
    def test_existing_account_is_linked_only_after_the_code_hsf_emailed(self):
        ticket, code = self.confirm()
        # nothing is linked, and no session, until the code from HSF's own email comes back
        self.assertEqual(self.links, {})
        self.assertEqual(self.mailed, [("pro@example.com", code)])
        r = self.connect(ticket, code)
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
        self.assertEqual(r.json()["status"], "confirm_email")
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


class ConnectTests(HsfSsoTestCase):
    """An HS Finest account claiming an existing HSF account's email (say, one made while accounts.hsfinest.com
    wasn't checking emails) gets nowhere without the code HSF sends to that inbox."""

    def test_someone_without_the_inbox_cannot_get_in(self):
        ticket, code = self.confirm(sub="hsf-evil")
        wrong = "000000" if code != "000000" else "111111"
        for _ in range(4):
            r = self.connect(ticket, wrong)
            self.assertEqual(r.status_code, 400)
            self.assertNotIn("access_token", r.json())
        self.assertEqual(self.connect(ticket, wrong).status_code, 410)  # the fifth wrong try uses the code up
        self.assertEqual(self.connect(ticket, code).status_code, 410)   # even the right code is dead now
        self.assertEqual(self.links, {})

    def test_code_and_ticket_work_once(self):
        ticket, code = self.confirm()
        self.assertEqual(self.connect(ticket, code).status_code, 200)
        self.assertEqual(self.connect(ticket, code).status_code, 410)
        # after that, HS Finest sign-in is simply a sign-in
        self.assertEqual(self.finish(self.code_for("hsf-1", "pro@example.com")).json()["status"], "signed_in")
        self.assertEqual(len(self.mailed), 1)

    def test_a_code_is_bound_to_the_hs_finest_user_it_was_sent_for(self):
        ticket_a, code_a = self.confirm(sub="hsf-a")
        ticket_b, _ = self.confirm(sub="hsf-b")   # a newer sign-in replaces a's code
        self.assertEqual(self.connect(ticket_a, code_a).status_code, 410)
        self.assertEqual(self.connect(ticket_b, code_a).status_code, 400)
        self.assertEqual(self.links, {})

    def test_forged_expired_or_other_tickets_are_refused(self):
        import jwt

        _, code = self.confirm()
        forged = jwt.encode({"typ": "hsf_connect", "sub": "hsf-1", "usr": "pro@example.com", "exp": 9999999999, "iss": "hsf-api"},
                            "wrong-secret-" + "y" * 40, algorithm="HS256")
        self.assertEqual(self.connect(forged, code).status_code, 410)
        with mock.patch("api.hsf_sso.time.time", return_value=0):
            old, old_code = self.confirm(sub="hsf-old")
        self.assertEqual(self.connect(old, old_code).status_code, 410)
        signup = self.finish(self.code_for("hsf-new", "new@example.com")).json()["signup_ticket"]
        self.assertEqual(self.connect(signup, code).status_code, 410)  # a signup ticket isn't a connect ticket
        self.assertEqual(self.links, {})

    def test_code_must_be_six_digits(self):
        ticket, _ = self.confirm()
        self.assertEqual(self.connect(ticket, "12ab56").status_code, 422)

    def test_no_code_sent_means_no_ticket(self):
        self.mail_works = False
        r = self.finish(self.code_for("hsf-1", "pro@example.com"))
        self.assertEqual(r.status_code, 503)
        self.assertNotIn("connect_ticket", r.json())

    def test_too_many_codes_this_hour(self):
        with mock.patch("db.hsf_connect_codes.create_code", return_value=None):
            r = self.finish(self.code_for("hsf-1", "pro@example.com"))
        self.assertEqual(r.status_code, 429)
        self.assertEqual(self.mailed, [])

    def test_account_turned_off_after_the_code_was_sent(self):
        ticket, code = self.confirm()
        self.accounts["pro@example.com"]["is_active"] = False
        self.assertEqual(self.connect(ticket, code).status_code, 403)
