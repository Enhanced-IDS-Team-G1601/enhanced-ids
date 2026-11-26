"""Create a private project .env without overwriting an existing file."""
from pathlib import Path
import secrets
import sys


ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / '.env.example'
DESTINATION = ROOT / '.env'
SECRET_KEYS = {
    'IDS_USER_PASSWORD': lambda: secrets.token_urlsafe(32),
    'IDS_ADMIN_PASSWORD': lambda: secrets.token_urlsafe(32),
    'IDS_SESSION_SECRET': lambda: secrets.token_urlsafe(48),
}


def main():
    if DESTINATION.exists():
        print('.env already exists; it was left unchanged.')
        return 1
    if not EXAMPLE.is_file():
        print('.env.example is missing; no file was created.', file=sys.stderr)
        return 1
    lines = EXAMPLE.read_text(encoding='utf-8').splitlines()
    generated = set()
    output = []
    for line in lines:
        key, separator, _ = line.partition('=')
        key = key.strip()
        if separator and key in SECRET_KEYS:
            output.append(f'{key}={SECRET_KEYS[key]()}')
            generated.add(key)
        else:
            output.append(line)
    if generated != set(SECRET_KEYS):
        print('.env.example is missing required secret keys; no file was created.', file=sys.stderr)
        return 1
    try:
        with DESTINATION.open('x', encoding='utf-8', newline='\n') as handle:
            handle.write('\n'.join(output) + '\n')
    except FileExistsError:
        print('.env already exists; it was left unchanged.')
        return 1
    try:
        DESTINATION.chmod(0o600)
    except OSError:
        pass
    print('Generated .env. Secret values were not displayed. Store the file securely.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
