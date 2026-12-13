import os
import unittest
from unittest.mock import patch

from fastapi import HTTPException, Response
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from database import auth_models, models  # noqa: F401
from database.database import Base
from database.auth_models import User
from routers.auth_router import LoginRequest, RegisterRequest, login, register
from services.security import create_access_token, verify_password


class AuthSecurityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.env = patch.dict(os.environ, {
            "JWT_SECRET_KEY": "test-only-session-secret-long-enough-to-meet-hs256-minimum",
            "ACCESS_TOKEN_HOURS": "1",
        })
        self.env.start()
        self.engine = create_engine("sqlite://", poolclass=StaticPool)
        Base.metadata.create_all(self.engine)
        self.db = Session(self.engine)

    def tearDown(self) -> None:
        self.db.close()
        Base.metadata.drop_all(self.engine)
        self.engine.dispose()
        self.env.stop()

    def test_register_sets_http_only_session_cookie(self) -> None:
        email, password = "person@example.com", "correct-horse"
        response = Response()
        result = register(RegisterRequest(email=email, password=password), response, self.db)
        self.assertEqual(result["user"]["email"], email)
        self.assertIn("httponly", response.headers["set-cookie"].lower())
        self.assertIn("access_token=", response.headers["set-cookie"])
        stored = self.db.query(User).filter(User.email == email).one().password_hash
        self.assertTrue(verify_password(password, stored))
        self.assertFalse(verify_password("wrong-password", stored))

    def test_register_rolls_back_when_session_secret_is_missing(self) -> None:
        email, password = "person@example.com", "correct-horse"
        with patch.dict(os.environ, {"JWT_SECRET_KEY": ""}):
            with self.assertRaisesRegex(RuntimeError, "JWT_SECRET_KEY must be configured"):
                register(RegisterRequest(email=email, password=password), Response(), self.db)

        self.assertIsNone(self.db.query(User).filter(User.email == email).first())
        result = register(RegisterRequest(email=email, password=password), Response(), self.db)
        self.assertEqual(result["user"]["email"], email)

    def test_login_rejects_wrong_password_and_accepts_the_right_one(self) -> None:
        email, password = "person@example.com", "correct-horse"
        register(RegisterRequest(email=email, password=password), Response(), self.db)
        with self.assertRaises(HTTPException) as raised:
            login(LoginRequest(email=email, password="wrong-password"), Response(), self.db)
        self.assertEqual(raised.exception.status_code, 401)
        response = Response()
        result = login(LoginRequest(email=email, password=password), response, self.db)
        self.assertEqual(result["user"]["email"], email)
        self.assertIn("access_token=", response.headers["set-cookie"])

    def test_session_token_is_signed_and_has_expiry(self) -> None:
        user = User(id=7, email="person@example.com", email_verified=True)
        token = create_access_token(user)
        import jwt

        claims = jwt.decode(token, "test-only-session-secret-long-enough-to-meet-hs256-minimum", algorithms=["HS256"])
        self.assertEqual(claims["sub"], "7")
        self.assertIn("exp", claims)


if __name__ == "__main__":
    unittest.main()
