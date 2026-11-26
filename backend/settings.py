"""Load project-root local settings and validate required auth secrets."""
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / '.env', override=False)

COOKIE_SECURE = os.environ.get('IDS_COOKIE_SECURE', 'false').strip().casefold() in {
    '1', 'true', 'yes', 'on'
}


def validate_security_settings():
    missing = [key for key in ('IDS_USER_PASSWORD', 'IDS_ADMIN_PASSWORD', 'IDS_SESSION_SECRET')
               if not os.environ.get(key, '').strip()]
    if missing:
        raise RuntimeError(
            'Security settings are incomplete. Configure IDS_USER_PASSWORD, '
            'IDS_ADMIN_PASSWORD, and IDS_SESSION_SECRET in the project-root .env file.'
        )
    user_password = os.environ['IDS_USER_PASSWORD']
    admin_password = os.environ['IDS_ADMIN_PASSWORD']
    session_secret = os.environ['IDS_SESSION_SECRET']
    if len(user_password) < 12 or len(admin_password) < 12:
        raise RuntimeError(
            'IDS_USER_PASSWORD and IDS_ADMIN_PASSWORD must each contain at least 12 characters.'
        )
    if user_password == admin_password:
        raise RuntimeError('IDS_USER_PASSWORD and IDS_ADMIN_PASSWORD must be different.')
    if len(session_secret) < 32:
        raise RuntimeError('IDS_SESSION_SECRET must contain at least 32 characters.')
    configured = (user_password, admin_password, session_secret)
    if any(value.strip().casefold().startswith(('replace-with-', 'change-me', 'your-secret'))
           for value in configured):
        raise RuntimeError('Replace the example credentials and session secret with private values.')
