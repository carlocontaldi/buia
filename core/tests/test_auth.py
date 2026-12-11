"""Tests for stable password-derived session signing keys."""
import os
import sys
import importlib.util
import time
import unittest
from pathlib import Path
from unittest.mock import patch

if not all(importlib.util.find_spec(m) for m in ("fastapi",)):
    raise unittest.SkipTest("fastapi is not installed here; run these tests in the agent container")

AGENT_DIR = Path(__file__).resolve().parents[1] / "agent"
sys.path.insert(0, str(AGENT_DIR))
import auth  # noqa: E402
from fastapi import Depends, FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

TEST_VALUE = "test"
OTHER_TEST_VALUE = "other"


class SessionKeyTests(unittest.TestCase):
    def tearDown(self):
        auth._derive_key.cache_clear()

    def test_key_is_stable_and_uses_a_32_byte_derived_key(self):
        with patch.dict(os.environ, {"BUIA_PASSWORD": TEST_VALUE, "BUIA_SESSION_SALT": "install-salt"}):
            first = auth.key()
            auth._derive_key.cache_clear()
            self.assertEqual(auth.key(), first)
        self.assertEqual(len(first), 32)

    def test_key_changes_when_password_or_install_salt_changes(self):
        with patch.dict(os.environ, {"BUIA_PASSWORD": TEST_VALUE, "BUIA_SESSION_SALT": "install-salt"}):
            original = auth.key()
        with patch.dict(os.environ, {"BUIA_PASSWORD": OTHER_TEST_VALUE, "BUIA_SESSION_SALT": "install-salt"}):
            password_changed = auth.key()
        with patch.dict(os.environ, {"BUIA_PASSWORD": TEST_VALUE, "BUIA_SESSION_SALT": "other-salt"}):
            salt_changed = auth.key()

        self.assertNotEqual(original, password_changed)
        self.assertNotEqual(original, salt_changed)

    def test_missing_salt_uses_the_compatible_fallback(self):
        with patch.dict(os.environ, {"BUIA_PASSWORD": TEST_VALUE}, clear=True):
            fallback = auth.key()
        with patch.dict(os.environ, {"BUIA_PASSWORD": TEST_VALUE, "BUIA_SESSION_SALT": "buia-session-v1"}, clear=True):
            self.assertEqual(auth.key(), fallback)

    def test_an_empty_salt_is_a_missing_salt(self):
        # docker-compose.yml passes BUIA_SESSION_SALT=${BUIA_SESSION_SALT:-}: an .env without the line reaches the agent as ""
        with patch.dict(os.environ, {"BUIA_PASSWORD": TEST_VALUE}, clear=True):
            fallback = auth.key()
        with patch.dict(os.environ, {"BUIA_PASSWORD": TEST_VALUE, "BUIA_SESSION_SALT": ""}, clear=True):
            self.assertEqual(auth.key(), fallback)


class LoginRouteTests(unittest.TestCase):
    """The login routes on a bare app wired like agent.py: router plus the app-wide require_login dependency."""

    def setUp(self):
        env = patch.dict(os.environ, {"BUIA_PASSWORD": TEST_VALUE, "BUIA_SESSION_SALT": "install-salt"})
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(auth._derive_key.cache_clear)
        auth.lockout.update(fails=0, until=0.0)
        self.addCleanup(auth.lockout.update, fails=0, until=0.0)
        app = FastAPI(dependencies=[Depends(auth.require_login)])
        app.include_router(auth.router)
        self.client = TestClient(app, base_url="http://localhost")  # test host is loopback; DevSkim: ignore DS162092

    def test_a_cookie_signed_while_no_password_is_set_never_counts(self):
        # without a password the signing key is derivable by anyone, so valid() must refuse every cookie
        with patch.dict(os.environ, {"BUIA_PASSWORD": ""}):
            auth._derive_key.cache_clear()
            expiry = str(int(time.time()) + 3600)
            token = f"{expiry}.{auth.sign(expiry)}"
            self.assertFalse(auth.valid(token))
        auth._derive_key.cache_clear()

    def test_a_malformed_session_cookie_is_a_401_never_a_500(self):
        # the cookie is client input: a non-ASCII byte in the MAC and a 5000-digit expiry used to raise inside valid()
        client = TestClient(self.client.app, base_url="http://localhost", raise_server_exceptions=False)  # DevSkim: ignore DS162092
        expiry = str(int(time.time()) + 3600).encode()
        for cookie in (expiry + b".\xe9", b"9" * 5000 + b".aa", b"abc", b"."):
            with self.subTest(cookie=cookie[:20]):
                resp = client.get("/api/session", headers={"cookie": b"buia_session=" + cookie})
                self.assertEqual(resp.status_code, 401)

    def test_login_without_a_password_in_env_is_a_503(self):
        with patch.dict(os.environ, {"BUIA_PASSWORD": ""}):
            self.assertEqual(self.client.post("/api/login", json={"password": ""}).status_code, 503)

    def test_login_sets_a_httponly_strict_cookie_and_answers_ok(self):
        resp = self.client.post("/api/login", json={"password": TEST_VALUE})
        self.assertEqual((resp.status_code, resp.json()), (200, {"ok": True}))
        cookie = resp.headers["set-cookie"].lower()
        self.assertIn("httponly", cookie)
        self.assertIn("samesite=strict", cookie)
        self.assertNotIn("secure", cookie)  # plain http on 127.0.0.1: a Secure cookie would be dropped
        https = self.client.post("/api/login", json={"password": TEST_VALUE}, headers={"x-forwarded-proto": "https"})
        self.assertIn("secure", https.headers["set-cookie"].lower())

    def test_the_session_route_answers_only_with_the_login_cookie(self):
        self.assertEqual(self.client.get("/api/session").status_code, 401)
        self.client.post("/api/login", json={"password": TEST_VALUE})
        resp = self.client.get("/api/session")
        self.assertEqual((resp.status_code, resp.json()), (200, {"ok": True}))

    def test_logout_clears_the_cookie(self):
        self.client.post("/api/login", json={"password": TEST_VALUE})
        resp = self.client.post("/api/logout")
        self.assertEqual((resp.status_code, resp.json()), (200, {"ok": True}))
        self.assertIn("max-age=0", resp.headers["set-cookie"].lower())
        self.assertEqual(self.client.get("/api/session").status_code, 401)


if __name__ == "__main__":
    unittest.main()
