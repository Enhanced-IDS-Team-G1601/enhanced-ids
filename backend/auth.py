"""Minimal signed-cookie role authentication for the local IDS dashboard."""
import hashlib
import hmac
import os
import time
import threading
import logging
import secrets

from fastapi import HTTPException, Request
from backend.settings import validate_security_settings

COOKIE_NAME = 'ids_session'
SESSION_SECONDS = 8 * 60 * 60
_active_sessions = {}
_session_lock = threading.Lock()
_logger = logging.getLogger('ids.security')


def _token_key(token):
    return hashlib.sha256(token.encode('utf-8')).hexdigest()


def _passwords():
    validate_security_settings()
    return os.environ.get('IDS_USER_PASSWORD', ''), os.environ.get('IDS_ADMIN_PASSWORD', '')


def _signing_key():
    validate_security_settings()
    return hashlib.sha256(os.environ['IDS_SESSION_SECRET'].encode('utf-8')).digest()


def authenticate(role, password):
    user_password, admin_password = _passwords()
    expected = {'user': user_password, 'admin': admin_password}.get(role)
    return bool(expected) and hmac.compare_digest(str(password), expected)


def make_session(role):
    expiry = int(time.time()) + SESSION_SECONDS
    payload = f'{role}.{expiry}.{secrets.token_urlsafe(16)}'
    signature = hmac.new(_signing_key(), payload.encode('ascii'), hashlib.sha256).hexdigest()
    token = f'{payload}.{signature}'
    now = int(time.time())
    with _session_lock:
        for key, session_expiry in list(_active_sessions.items()):
            if session_expiry < now:
                _active_sessions.pop(key, None)
        _active_sessions[_token_key(token)] = expiry
    return token


def revoke_session(token):
    if token:
        with _session_lock:
            _active_sessions.pop(_token_key(token), None)


def get_role(request: Request):
    token = request.cookies.get(COOKIE_NAME, '')
    try:
        role, expiry_text, nonce, signature = token.split('.', 3)
        expiry = int(expiry_text)
        payload = f'{role}.{expiry}.{nonce}'
        expected = hmac.new(_signing_key(), payload.encode('ascii'), hashlib.sha256).hexdigest()
        if role not in {'user', 'admin'} or expiry < int(time.time()) or not hmac.compare_digest(signature, expected):
            raise ValueError('invalid session')
        with _session_lock:
            if _active_sessions.get(_token_key(token)) != expiry:
                raise ValueError('inactive session')
        return role
    except (ValueError, TypeError):
        client = request.client.host if request.client else 'unknown'
        fingerprint = hashlib.sha256(client.encode('utf-8', 'replace')).hexdigest()[:12]
        _logger.warning('unauthorized_request client=%s path=%s', fingerprint, request.url.path)
        raise HTTPException(status_code=401, detail='Please sign in to use the IDS dashboard.')


def require_role(request: Request, required_role=None):
    role = get_role(request)
    if required_role and role != required_role:
        client = request.client.host if request.client else 'unknown'
        fingerprint = hashlib.sha256(client.encode('utf-8', 'replace')).hexdigest()[:12]
        _logger.warning('forbidden_request client=%s path=%s role=%s', fingerprint, request.url.path, role)
        raise HTTPException(status_code=403, detail='Administrator access is required for this operation.')
    return role
