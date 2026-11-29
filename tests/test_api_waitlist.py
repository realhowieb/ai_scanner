"""POST /v1/public/waitlist: the TollGuard waitlist on hsfinest.com/tollguard."""
import unittest
from unittest import mock

from tests.test_api_v1 import DEPS, ApiTestCase


@unittest.skipUnless(DEPS, "needs fastapi, httpx, PyJWT and bcrypt")
class WaitlistTests(ApiTestCase):
    def setUp(self):
        super().setUp()
        self.rows = {}  # (email, product) -> surface
        self.down = False

        def join(email, product, surface=None):
            if self.down:
                return None
            if (email, product) in self.rows:
                return False
            self.rows[(email, product)] = surface
            return True

        mock.patch("db.waitlist.join", side_effect=join).start()

    def post(self, **body):
        return self.client.post("/v1/public/waitlist", json={"product": "tollguard", **body})

    def test_joins_once_and_answers_the_same_either_way(self):
        first = self.post(email="  Driver@Example.com ", surface="tollguard")
        again = self.post(email="driver@example.com")
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(first.json(), again.json())
        self.assertIn("TollGuard", first.json()["message"])
        self.assertEqual(self.rows, {("driver@example.com", "tollguard"): "tollguard"})

    def test_bots_filling_the_trap_field_are_not_saved(self):
        r = self.post(email="bot@example.com", website="http://spam.example")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.rows, {})

    def test_bad_email_and_unknown_product(self):
        self.assertEqual(self.post(email="not-an-email").status_code, 422)
        self.assertEqual(self.client.post("/v1/public/waitlist", json={"email": "a@example.com", "product": "other"}).status_code, 422)

    def test_database_down(self):
        self.down = True
        self.assertEqual(self.post(email="a@example.com").status_code, 503)

    def test_limited_per_address(self):
        codes = [self.post(email=f"p{i}@example.com").status_code for i in range(6)]
        self.assertEqual(codes[-1], 429)
