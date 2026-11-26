"""Small, dependency-free request limits for the single-process local app."""
import hashlib
import logging
import threading
import time
from collections import defaultdict, deque

from starlette.responses import JSONResponse

logger = logging.getLogger('ids.security')


class WindowLimiter:
    def __init__(self, limit, window_seconds):
        self.limit = limit
        self.window_seconds = window_seconds
        self._events = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key):
        now = time.monotonic()
        with self._lock:
            if len(self._events) > 4096:
                cutoff = now - self.window_seconds
                for old_key, old_events in list(self._events.items()):
                    while old_events and now - old_events[0] >= self.window_seconds:
                        old_events.popleft()
                    if not old_events or old_events[0] < cutoff:
                        self._events.pop(old_key, None)
                while len(self._events) > 4096:
                    self._events.pop(next(iter(self._events)))
            events = self._events[key]
            while events and now - events[0] >= self.window_seconds:
                events.popleft()
            if len(events) >= self.limit:
                return False, max(1, int(self.window_seconds - (now - events[0])))
            events.append(now)
            return True, 0


class LoginFailureTracker:
    """Progressively delay repeat failures, with automatic decay and no lockout."""
    def __init__(self, window_seconds=900, max_delay_seconds=16):
        self.window_seconds = window_seconds
        self.max_delay_seconds = max_delay_seconds
        self._failures = {}
        self._lock = threading.Lock()

    def _clean(self, now):
        stale = [key for key, value in self._failures.items()
                 if now - value['last_failure'] >= self.window_seconds]
        for key in stale:
            self._failures.pop(key, None)
        while len(self._failures) > 10000:
            oldest = min(self._failures, key=lambda key: self._failures[key]['last_failure'])
            self._failures.pop(oldest, None)

    def check(self, ip, account):
        now = time.monotonic()
        with self._lock:
            self._clean(now)
            delays = []
            for key in (('ip', ip), ('account', account)):
                failure = self._failures.get(key)
                if failure:
                    delays.append(max(0, failure['blocked_until'] - now))
            wait = max(delays, default=0)
            return max(0, int(wait + 0.999))

    def fail(self, ip, account):
        now = time.monotonic()
        with self._lock:
            self._clean(now)
            for key in (('ip', ip), ('account', account)):
                failure = self._failures.setdefault(
                    key, {'count': 0, 'last_failure': now, 'blocked_until': 0}
                )
                failure['count'] += 1
                failure['last_failure'] = now
                delay = min(self.max_delay_seconds, 2 ** max(0, failure['count'] - 2))
                failure['blocked_until'] = now + delay

    def succeed(self, ip, account):
        with self._lock:
            self._failures.pop(('ip', ip), None)
            self._failures.pop(('account', account), None)


login_failures = LoginFailureTracker()


class ApiSecurityMiddleware:
    """Apply per-process API pacing, bounded request bodies and safe headers."""
    MAX_REQUEST_BYTES = 26 * 1024 * 1024
    GENERAL_LIMIT = WindowLimiter(240, 60)
    INFERENCE_LIMIT = WindowLimiter(12, 60)
    CSV_LIMIT = WindowLimiter(3, 60)
    EVALUATION_LIMIT = WindowLimiter(3, 60)
    EXPENSIVE_REQUESTS = threading.BoundedSemaphore(2)
    BODY_REQUESTS = threading.BoundedSemaphore(8)

    def __init__(self, app):
        self.app = app

    @staticmethod
    def _response(send, status, detail, headers=None):
        response = JSONResponse({'detail': detail}, status_code=status, headers=headers)
        return response({'type': 'http', 'asgi': {'version': '3.0'}}, None, send)

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message):
            if message['type'] == 'http.response.start':
                headers = list(message.get('headers', []))
                existing = {key.lower() for key, _ in headers}
                secure = scope.get('scheme') == 'https'
                defaults = [
                    (b'x-content-type-options', b'nosniff'),
                    (b'x-frame-options', b'DENY'),
                    (b'referrer-policy', b'strict-origin-when-cross-origin'),
                    (b'permissions-policy', b'camera=(), microphone=(), geolocation=()'),
                ]
                if secure:
                    defaults.append((b'strict-transport-security', b'max-age=31536000; includeSubDomains'))
                headers.extend((key, value) for key, value in defaults if key not in existing)
                message['headers'] = headers
            await send(message)

        path = scope.get('path', '')
        expensive = False
        body_slot_acquired = False

        def release_body_slot():
            nonlocal body_slot_acquired
            if body_slot_acquired:
                self.BODY_REQUESTS.release()
                body_slot_acquired = False

        if path.startswith('/api/'):
            client = scope.get('client')
            ip = client[0] if client else 'unknown'
            fingerprint = hashlib.sha256(ip.encode('utf-8', 'replace')).hexdigest()[:12]
            limiter = self.GENERAL_LIMIT
            if path in {'/api/analyze', '/api/research/shap/global'}:
                limiter = self.INFERENCE_LIMIT
            if path == '/api/analyze/csv':
                limiter = self.CSV_LIMIT
            if '/evaluate' in path or path in {'/api/research/loafo', '/api/research/loafo/upload', '/api/evaluation/nsl-kdd'}:
                limiter = self.EVALUATION_LIMIT
            expensive = (limiter is not self.GENERAL_LIMIT
                         and path != '/api/robustness/evaluate')
            allowed, retry = limiter.allow((fingerprint, path if limiter is not self.GENERAL_LIMIT else 'api'))
            if not allowed:
                logger.warning('api_rate_limit client=%s path=%s', fingerprint, path)
                await self._response(send_with_headers, 429, 'Request limit reached. Try again later.',
                                     {'Retry-After': str(retry)})
                return

            length = next((value for key, value in scope.get('headers', [])
                           if key.lower() == b'content-length'), None)
            if length:
                try:
                    if int(length) > self.MAX_REQUEST_BYTES:
                        logger.warning('api_request_rejected client=%s reason=body_too_large', fingerprint)
                        await self._response(send_with_headers, 413, 'Request body exceeds the 26 MB limit.')
                        return
                except ValueError:
                    logger.warning('api_request_rejected client=%s reason=invalid_content_length', fingerprint)
                    await self._response(send_with_headers, 400, 'Invalid request length.')
                    return

            if scope.get('method') not in {'GET', 'HEAD', 'OPTIONS'}:
                if not self.BODY_REQUESTS.acquire(blocking=False):
                    logger.warning('api_concurrency_limit client=%s path=%s', fingerprint, path)
                    await self._response(send_with_headers, 503, 'API capacity is busy. Try again shortly.',
                                         {'Retry-After': '5'})
                    return
                body_slot_acquired = True
                messages = []
                size = 0
                while True:
                    message = await receive()
                    if message['type'] == 'http.disconnect':
                        release_body_slot()
                        return
                    chunk = message.get('body', b'')
                    size += len(chunk)
                    if size > self.MAX_REQUEST_BYTES:
                        logger.warning('api_request_rejected client=%s reason=body_too_large', fingerprint)
                        release_body_slot()
                        await self._response(send_with_headers, 413, 'Request body exceeds the 26 MB limit.')
                        return
                    messages.append(message)
                    if not message.get('more_body', False):
                        break
                iterator = iter(messages)
                original_receive = receive
                async def replay_body():
                    try:
                        return next(iterator)
                    except StopIteration:
                        return await original_receive()
                receive = replay_body

        if path.startswith('/api/') and expensive:
            if not self.EXPENSIVE_REQUESTS.acquire(blocking=False):
                release_body_slot()
                await self._response(send_with_headers, 503, 'Analysis capacity is busy. Try again shortly.',
                                     {'Retry-After': '5'})
                return
            try:
                await self.app(scope, receive, send_with_headers)
            finally:
                self.EXPENSIVE_REQUESTS.release()
                release_body_slot()
            return
        try:
            await self.app(scope, receive, send_with_headers)
        finally:
            release_body_slot()
