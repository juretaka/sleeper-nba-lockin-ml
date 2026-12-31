"""Firebase Auth ID-token verification and runtime config loader (optional cloud mode)."""

from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from sleeper_lockin.config import find_repo_root

logger = logging.getLogger("sleeper_lockin.auth")

_ADMIN_APP_LOCK = threading.Lock()
_ADMIN_APPS: dict[str, Any] = {}

_PUBLIC_CLIENT_KEYS = (
    "apiKey",
    "authDomain",
    "projectId",
    "storageBucket",
    "messagingSenderId",
    "appId",
    "firestoreDatabaseId",
)


@dataclass(frozen=True)
class AuthUser:
    """Verified caller identity extracted from a Firebase Auth ID token."""

    uid: str
    email: str | None = None
    email_verified: bool = False
    name: str | None = None


@dataclass(frozen=True)
class AuthVerifyResult:
    """Detailed outcome of bearer-token verification for diagnostics and logging."""

    user: AuthUser | None
    error_code: str | None = None
    error_detail: str | None = None
    fallback_used: bool = False


@dataclass(frozen=True)
class FirebaseRuntimeConfig:
    """Resolved Firebase client/server configuration (disabled in local dev mode)."""

    enabled: bool = False
    client_config: dict[str, Any] | None = None
    project_id: str | None = None
    firestore_database_id: str | None = None
    admin_emails: frozenset[str] = frozenset()


def _parse_admin_emails() -> frozenset[str]:
    raw = os.getenv("ADMIN_EMAILS", "")
    emails = {part.strip().lower() for part in raw.split(",") if part.strip()}
    return frozenset(emails)


def load_firebase_runtime_config(root_dir: Path | None = None) -> FirebaseRuntimeConfig:
    """Load `firebase-applet-config.json` (or `FIREBASE_CONFIG_PATH`) when present.

    Returns a disabled config when missing or incomplete in local dev (`K_SERVICE` unset)
    so `sleeper-lockin serve` and tests continue working with zero cloud dependencies.
    On Cloud Run (`K_SERVICE` set), fails closed by raising `RuntimeError` unless
    `ALLOW_UNAUTHENTICATED_CLOUD_DEV` is explicitly enabled.
    """
    admin_emails = _parse_admin_emails()
    is_cloud_run = bool(os.getenv("K_SERVICE", "").strip())
    allow_unauth_cloud = os.getenv("ALLOW_UNAUTHENTICATED_CLOUD_DEV", "").strip().lower() in {"1", "true", "yes"}

    def _fail_or_disable(reason: str) -> FirebaseRuntimeConfig:
        if is_cloud_run and not allow_unauth_cloud:
            raise RuntimeError(
                f"Firebase runtime config required on Cloud Run (K_SERVICE={os.getenv('K_SERVICE')}): {reason}"
            )
        return FirebaseRuntimeConfig(enabled=False, admin_emails=admin_emails)

    env_path = os.getenv("FIREBASE_CONFIG_PATH", "").strip()
    cfg_path = Path(env_path) if env_path else ((Path(root_dir) if root_dir else find_repo_root()) / "firebase-applet-config.json")
    if not cfg_path.exists() or not cfg_path.is_file():
        return _fail_or_disable(f"config file not found at {cfg_path}")

    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return _fail_or_disable(f"failed to read/parse config file ({type(exc).__name__})")

    if not isinstance(raw, dict):
        return _fail_or_disable("config JSON root must be an object")

    api_key = str(raw.get("apiKey") or "").strip()
    project_id = str(raw.get("projectId") or "").strip()
    if not api_key or not project_id:
        return _fail_or_disable("config missing required apiKey or projectId")

    client_cfg: dict[str, Any] = {}
    for key in _PUBLIC_CLIENT_KEYS:
        val = raw.get(key)
        if val is not None and str(val).strip():
            client_cfg[key] = str(val).strip()

    db_id_raw = client_cfg.get("firestoreDatabaseId")
    db_id = str(db_id_raw).strip() if db_id_raw else None

    return FirebaseRuntimeConfig(
        enabled=True,
        client_config=client_cfg,
        project_id=project_id,
        firestore_database_id=db_id,
        admin_emails=admin_emails,
    )


def get_firebase_admin_app(cfg: FirebaseRuntimeConfig) -> Any:
    """Return a cached Firebase Admin SDK app initialized with ADC for `cfg.project_id`."""
    if not cfg.enabled or not cfg.project_id:
        raise RuntimeError("Firebase Admin SDK requested while Firebase config is disabled.")

    key = cfg.project_id
    with _ADMIN_APP_LOCK:
        existing = _ADMIN_APPS.get(key)
        if existing is not None:
            return existing

        import firebase_admin

        app_name = f"sleeper-lockin-{key}"
        try:
            app = firebase_admin.get_app(app_name)
        except ValueError:
            app = firebase_admin.initialize_app(options={"projectId": key}, name=app_name)
        _ADMIN_APPS[key] = app
        return app


def _classify_firebase_auth_error(exc: BaseException, fb_auth: Any) -> tuple[str, bool]:
    """Return `(error_code, is_definitive_rejection)` for a Firebase Admin auth exception."""
    checks = (
        ("RevokedIdTokenError", "token_revoked"),
        ("ExpiredIdTokenError", "token_expired"),
        ("UserDisabledError", "user_disabled"),
        ("InvalidIdTokenError", "token_invalid"),
    )
    exc_name = type(exc).__name__
    for attr_name, code in checks:
        cls = getattr(fb_auth, attr_name, None)
        if isinstance(cls, type) and issubclass(cls, BaseException) and isinstance(exc, cls):
            return code, True
        if exc_name == attr_name:
            return code, True
    return "verify_error", False


def _call_verify_id_token(
    fb_auth: Any,
    token: str,
    app: Any,
    *,
    check_revoked: bool,
    clock_skew_seconds: int,
) -> dict[str, Any]:
    """Call `verify_id_token` with `clock_skew_seconds`, falling back if SDK lacks the kwarg."""
    try:
        return fb_auth.verify_id_token(
            token,
            app=app,
            check_revoked=check_revoked,
            clock_skew_seconds=clock_skew_seconds,
        )
    except TypeError as exc:
        if "clock_skew_seconds" in str(exc):
            return fb_auth.verify_id_token(token, app=app, check_revoked=check_revoked)
        raise


def _user_from_decoded(decoded: Any) -> AuthUser | None:
    if not isinstance(decoded, dict):
        return None
    uid = str(decoded.get("uid") or "").strip()
    if not uid:
        return None
    email_raw = decoded.get("email")
    email = str(email_raw).strip() if isinstance(email_raw, str) and email_raw.strip() else None
    name_raw = decoded.get("name")
    name = str(name_raw).strip() if isinstance(name_raw, str) and name_raw.strip() else None
    return AuthUser(
        uid=uid,
        email=email,
        email_verified=(decoded.get("email_verified") is True),
        name=name,
    )


def verify_bearer_token_detailed(
    auth_header: str | None,
    cfg: FirebaseRuntimeConfig,
    verifier: Callable[[str], dict[str, Any]] | None = None,
    *,
    check_revoked: bool = False,
    clock_skew_seconds: int = 30,
) -> AuthVerifyResult:
    """Verify a `Bearer <id_token>` header and return structured user/error metadata."""
    if not cfg.enabled:
        return AuthVerifyResult(user=None, error_code="auth_disabled", error_detail="Firebase auth disabled")
    if not auth_header or not isinstance(auth_header, str):
        return AuthVerifyResult(user=None, error_code="missing_header", error_detail="Missing Authorization header")
    parts = auth_header.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return AuthVerifyResult(user=None, error_code="malformed_header", error_detail="Authorization header is not Bearer scheme")
    token = parts[1].strip()
    if not token:
        return AuthVerifyResult(user=None, error_code="empty_token", error_detail="Bearer token is empty")

    fallback_used = False
    if verifier is not None:
        try:
            decoded = verifier(token)
        except Exception as exc:
            logger.warning(
                "Auth token rejected by custom verifier",
                extra={
                    "event": "auth_verify_failed",
                    "auth_error_code": "verifier_rejected",
                    "error_type": type(exc).__name__,
                    "auth_error_detail": str(exc)[:300],
                    "check_revoked": bool(check_revoked),
                    "project_id": cfg.project_id,
                },
            )
            return AuthVerifyResult(user=None, error_code="verifier_rejected", error_detail=type(exc).__name__)
    else:
        from firebase_admin import auth as fb_auth

        app = get_firebase_admin_app(cfg)
        try:
            decoded = _call_verify_id_token(
                fb_auth,
                token,
                app,
                check_revoked=check_revoked,
                clock_skew_seconds=clock_skew_seconds,
            )
        except Exception as exc:
            code, is_definitive = _classify_firebase_auth_error(exc, fb_auth)
            detail = str(exc)[:300]
            if check_revoked and not is_definitive:
                logger.warning(
                    "Firebase revocation lookup failed; falling back to local JWT verification",
                    extra={
                        "event": "auth_revocation_lookup_fallback",
                        "error_type": type(exc).__name__,
                        "auth_error_detail": detail,
                        "project_id": cfg.project_id,
                    },
                )
                try:
                    decoded = _call_verify_id_token(
                        fb_auth,
                        token,
                        app,
                        check_revoked=False,
                        clock_skew_seconds=clock_skew_seconds,
                    )
                    fallback_used = True
                except Exception as exc2:
                    code2, _ = _classify_firebase_auth_error(exc2, fb_auth)
                    detail2 = str(exc2)[:300]
                    logger.warning(
                        "Firebase ID token verification failed after revocation fallback",
                        extra={
                            "event": "auth_verify_failed",
                            "auth_error_code": code2,
                            "error_type": type(exc2).__name__,
                            "auth_error_detail": detail2,
                            "check_revoked": False,
                            "project_id": cfg.project_id,
                        },
                    )
                    return AuthVerifyResult(user=None, error_code=code2, error_detail=detail2, fallback_used=True)
            else:
                logger.warning(
                    "Firebase ID token verification failed",
                    extra={
                        "event": "auth_verify_failed",
                        "auth_error_code": code,
                        "error_type": type(exc).__name__,
                        "auth_error_detail": detail,
                        "check_revoked": bool(check_revoked),
                        "project_id": cfg.project_id,
                    },
                )
                return AuthVerifyResult(user=None, error_code=code, error_detail=detail)

    user = _user_from_decoded(decoded)
    if user is None:
        logger.warning(
            "Verified token payload missing required uid",
            extra={
                "event": "auth_verify_failed",
                "auth_error_code": "missing_uid",
                "project_id": cfg.project_id,
            },
        )
        return AuthVerifyResult(user=None, error_code="missing_uid", error_detail="Token payload missing uid", fallback_used=fallback_used)
    return AuthVerifyResult(user=user, fallback_used=fallback_used)


def verify_bearer_token(
    auth_header: str | None,
    cfg: FirebaseRuntimeConfig,
    verifier: Callable[[str], dict[str, Any]] | None = None,
    *,
    check_revoked: bool = False,
) -> AuthUser | None:
    """Cryptographically verify a `Bearer <id_token>` header and return `AuthUser` or `None`."""
    return verify_bearer_token_detailed(
        auth_header,
        cfg,
        verifier=verifier,
        check_revoked=check_revoked,
    ).user


def is_admin_user(user: AuthUser | None, cfg: FirebaseRuntimeConfig) -> bool:
    """Return True when `user` is permitted to trigger admin actions (`ADMIN_EMAILS`)."""
    if user is None or not cfg.admin_emails:
        return False
    return bool(user.email_verified and user.email and user.email.lower() in cfg.admin_emails)
