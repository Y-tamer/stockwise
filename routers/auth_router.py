import os

import jwt
from fastapi import APIRouter, Depends, HTTPException, Response
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy.orm import Session

from database.auth_models import OAuthIdentity, User
from database.dependencies import get_db
from services.security import create_access_token, get_current_user, hash_password, verify_password


router = APIRouter(prefix="/auth", tags=["Authentication"])


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    full_name: str | None = None


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenRequest(BaseModel):
    id_token: str
    display_name: str | None = None


def _user_payload(user: User) -> dict:
    return {"id": user.id, "email": user.email, "full_name": user.full_name}


def _set_session_token(response: Response, user: User, token: str) -> dict:
    same_site = os.getenv("COOKIE_SAMESITE", "lax").lower()
    secure_cookie = os.getenv("COOKIE_SECURE", "false").lower() == "true" or same_site == "none"
    response.set_cookie(
        "access_token",
        token,
        httponly=True,
        secure=secure_cookie,
        samesite=same_site,
        max_age=int(os.getenv("ACCESS_TOKEN_HOURS", "8")) * 3600,
        path="/",
    )
    return {"user": _user_payload(user)}


def _set_session(response: Response, user: User) -> dict:
    return _set_session_token(response, user, create_access_token(user))


@router.post("/register")
def register(payload: RegisterRequest, response: Response, db: Session = Depends(get_db)):
    email = str(payload.email).lower()
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(status_code=409, detail="An account with this email already exists")
    user = User(email=email, full_name=payload.full_name, password_hash=hash_password(payload.password), email_verified=True)
    db.add(user)
    try:
        db.flush()
        token = create_access_token(user)
        db.commit()
    except Exception:
        db.rollback()
        raise
    return _set_session_token(response, user, token)


@router.post("/login")
def login(payload: LoginRequest, response: Response, db: Session = Depends(get_db)):
    email = str(payload.email).lower()
    user = db.query(User).filter(User.email == email).first()
    if user is None or not user.is_active or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    return _set_session(response, user)


@router.get("/me")
def current_account(user: User = Depends(get_current_user)):
    return _user_payload(user)


@router.post("/logout")
def logout(response: Response):
    response.delete_cookie("access_token", path="/", httponly=True, samesite=os.getenv("COOKIE_SAMESITE", "lax").lower())
    return {"message": "Signed out"}


def _resolve_oauth_user(provider: str, subject: str, email: str | None, name: str | None, db: Session) -> User:
    identity = db.query(OAuthIdentity).filter_by(provider=provider, subject=subject).first()
    if identity:
        return identity.user
    if not email:
        raise HTTPException(status_code=400, detail="Provider did not return a usable email")
    user = db.query(User).filter(User.email == email.lower()).first()
    if user is None:
        user = User(email=email.lower(), full_name=name, email_verified=True)
        db.add(user)
        db.flush()
    db.add(OAuthIdentity(user_id=user.id, provider=provider, subject=subject))
    db.commit()
    db.refresh(user)
    return user


@router.post("/google")
def google_sign_in(payload: TokenRequest, response: Response, db: Session = Depends(get_db)):
    audience = os.getenv("GOOGLE_CLIENT_ID")
    if not audience:
        raise HTTPException(status_code=503, detail="Google Sign-In is not configured")
    try:
        claims = id_token.verify_oauth2_token(payload.id_token, google_requests.Request(), audience)
    except Exception as exc:
        raise HTTPException(status_code=401, detail="Google token is invalid") from exc
    if not claims.get("email_verified"):
        raise HTTPException(status_code=401, detail="Google email is not verified")
    user = _resolve_oauth_user("google", claims["sub"], claims.get("email"), claims.get("name"), db)
    return _set_session(response, user)


@router.post("/apple")
def apple_sign_in(payload: TokenRequest, response: Response, db: Session = Depends(get_db)):
    audience = os.getenv("APPLE_CLIENT_ID")
    if not audience:
        raise HTTPException(status_code=503, detail="Apple Sign-In is not configured")
    try:
        jwks = jwt.PyJWKClient("https://appleid.apple.com/auth/keys")
        key = jwks.get_signing_key_from_jwt(payload.id_token).key
        claims = jwt.decode(payload.id_token, key, algorithms=["RS256"], audience=audience, issuer="https://appleid.apple.com")
    except Exception as exc:
        raise HTTPException(status_code=401, detail="Apple token is invalid") from exc
    email = claims.get("email")
    if not email or str(claims.get("email_verified", "")).lower() not in {"true", "1"}:
        raise HTTPException(status_code=401, detail="Apple email is not verified")
    user = _resolve_oauth_user("apple", claims["sub"], email, payload.display_name, db)
    return _set_session(response, user)
