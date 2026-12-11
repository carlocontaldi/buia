"""Tests for stable password-derived session signing keys."""
import hashlib
import os
import sys
import importlib.util
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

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

    def test_the_key_is_scrypt_with_these_parameters(self):
        # spelled out on purpose: a change of n, r, p or the length ends every session, and a smaller n makes guessing cheaper
        with patch.dict(os.environ, {"BUIA_PASSWORD": TEST_VALUE, "BUIA_SESSION_SALT": "install-salt"}):
            expected = hashlib.scrypt(TEST_VALUE.encode(), salt=b"install-salt", n=16384, r=8, p=1, dklen=32)
            self.assertEqual(auth.key(), expected)

    def test_the_key_is_derived_once_not_on_every_request(self):
        with patch.dict(os.environ, {"BUIA_PASSWORD": TEST_VALUE, "BUIA_SESSION_SALT": "install-salt"}):
            auth.key()
            auth.key()
            self.assertEqual(auth._derive_key.cache_info().hits, 1)

    def test_only_one_derived_key_is_kept_in_memory(self):
        self.assertEqual(auth._derive_key.cache_info().maxsize, 1)


class FreshProcessTests(unittest.TestCase):
    def test_the_lockout_starts_clear(self):
        # the other tests reset auth.lockout in setUp, which would hide a wrong starting value: load the file again
        # under another name (not importlib.reload, which would touch the module the other tests use)
        spec = importlib.util.spec_from_file_location("auth_fresh", AGENT_DIR / "auth.py")
        fresh = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fresh)
        self.assertEqual(fresh.lockout, {"fails": 0, "until": 0.0})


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


class FrozenClockLoginTests(unittest.TestCase):
    """Login on a bare app with the clock under the test's control and no real one-second wait after a wrong password."""
    T0 = 1_800_000_000.0

    def setUp(self):
        env = patch.dict(os.environ, {"BUIA_PASSWORD": TEST_VALUE, "BUIA_SESSION_SALT": "install-salt"})
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(auth._derive_key.cache_clear)
        auth.lockout.update(fails=0, until=0.0)
        self.addCleanup(auth.lockout.update, fails=0, until=0.0)
        self.now = self.T0
        self.sleep = AsyncMock()
        # auth looks time and asyncio up in its own namespace: the real modules stay untouched for the test client
        for name, fake in (("time", SimpleNamespace(time=lambda: self.now)), ("asyncio", SimpleNamespace(sleep=self.sleep))):
            patcher = patch.object(auth, name, fake)
            patcher.start()
            self.addCleanup(patcher.stop)
        app = FastAPI(dependencies=[Depends(auth.require_login)])
        app.include_router(auth.router)
        self.client = TestClient(app, base_url="http://localhost")  # DevSkim: ignore DS162092

    def login(self, password):
        return self.client.post("/api/login", json={"password": password})

    def wrong(self, times):
        return [self.login("wrong").status_code for _ in range(times)]


class LockoutTests(FrozenClockLoginTests):
    def test_a_wrong_password_is_a_401_after_a_one_second_wait(self):
        self.assertEqual(self.login("wrong").status_code, 401)
        self.sleep.assert_awaited_once_with(1)

    def test_the_right_password_does_not_wait(self):
        self.assertEqual(self.login(TEST_VALUE).status_code, 200)
        self.sleep.assert_not_awaited()

    def test_five_wrong_passwords_in_a_row_lock_out_even_the_right_one(self):
        self.assertEqual(self.wrong(5), [401] * 5)
        self.assertEqual(self.login(TEST_VALUE).status_code, 429)

    def test_four_wrong_passwords_do_not_lock(self):
        self.wrong(4)
        self.assertEqual(self.login(TEST_VALUE).status_code, 200)

    def test_a_good_login_starts_the_count_again(self):
        self.wrong(4)
        self.login(TEST_VALUE)
        self.assertEqual(self.wrong(5), [401] * 5)
        self.assertEqual(self.login(TEST_VALUE).status_code, 429)

    def test_the_lock_lasts_one_minute_and_then_five_more_failures_lock_again(self):
        self.wrong(5)
        self.now = self.T0 + 59.5
        self.assertEqual(self.login(TEST_VALUE).status_code, 429)
        self.now = self.T0 + 60.5
        self.assertEqual(self.wrong(5), [401] * 5)
        self.assertEqual(self.login(TEST_VALUE).status_code, 429)


class SessionLengthTests(FrozenClockLoginTests):
    DAYS_30 = 30 * 86400

    def test_the_cookie_lasts_30_days(self):
        resp = self.login(TEST_VALUE)
        self.assertIn(f"max-age={self.DAYS_30}", resp.headers["set-cookie"].lower())
        self.assertEqual(int(self.client.cookies["buia_session"].split(".")[0]), int(self.T0) + self.DAYS_30)

    def test_the_session_ends_at_the_expiry(self):
        self.login(TEST_VALUE)
        self.now = self.T0 + self.DAYS_30 - 1
        self.assertEqual(self.client.get("/api/session").status_code, 200)
        self.now = self.T0 + self.DAYS_30 + 1
        self.assertEqual(self.client.get("/api/session").status_code, 401)


if __name__ == "__main__":
    unittest.main()
