import os
import sys
import types
import unittest
import asyncio
from io import BytesIO
from unittest.mock import patch

from fastapi import HTTPException, Response
from starlette.requests import Request


class ApiHandlerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.environment = patch.dict(os.environ, {
            'IDS_USER_PASSWORD': 'test-user-password-only',
            'IDS_ADMIN_PASSWORD': 'test-admin-password-only',
            'IDS_SESSION_SECRET': 'test-session-secret-' * 3,
            'IDS_COOKIE_SECURE': 'true',
        })
        cls.environment.start()
        if 'shap' not in sys.modules:
            try:
                import shap  # noqa: F401
            except ImportError:
                sys.modules['shap'] = types.ModuleType('shap')
                cls.shap_stubbed = True
            else:
                cls.shap_stubbed = False
        else:
            cls.shap_stubbed = False
        from backend.main import app
        cls.app = app
        cls.app.router.on_startup[0]()

    @classmethod
    def tearDownClass(cls):
        if cls.shap_stubbed:
            sys.modules.pop('shap', None)
        cls.environment.stop()

    def request(self, cookie=None):
        headers = [(b'host', b'testserver')]
        if cookie:
            headers.append((b'cookie', f'ids_session={cookie}'.encode('ascii')))
        scope = {
            'type': 'http', 'asgi': {'version': '3.0'}, 'http_version': '1.1',
            'method': 'GET', 'scheme': 'http', 'path': '/', 'raw_path': b'/',
            'query_string': b'', 'headers': headers, 'client': ('testclient', 1),
            'server': ('testserver', 80),
        }
        return Request(scope)

    def signed_in_request(self, role='user'):
        from backend.main import LoginInput, login
        response = Response()
        password = 'test-admin-password-only' if role == 'admin' else 'test-user-password-only'
        request = self.request()
        login(LoginInput(role=role, password=password), request, response)
        cookie = response.headers['set-cookie'].split(';', 1)[0].split('=', 1)[1]
        return self.request(cookie), response

    def test_dashboard_status_and_route_registration(self):
        from backend import main
        self.assertTrue(os.path.isfile(main.read_index().path))
        status = main.get_status()
        self.assertIn('model_trained', status)
        paths = {route.path for route in main.app.routes}
        self.assertIn('/api/analyze/csv', paths)
        self.assertIn('/api/research/loafo', paths)
        self.assertIn('/api/research/shap/global', paths)
        self.assertNotIn('/docs', paths)
        self.assertNotIn('/openapi.json', paths)
        self.assertEqual(main._hide_internal_paths({
            'data_source': 'C:\\private\\datasets.zip',
            'nested': {'training_source': 'D:\\private\\train.csv'},
            'reason': 'Could not read C:\\private\\train.csv',
        }), {
            'data_source': 'configured dataset source',
            'nested': {'training_source': 'configured dataset source'},
            'reason': 'Evaluation failed because of a configured data-source issue.',
        })

    def test_authentication_roles_and_cookie_flags(self):
        from backend import main
        self.assertEqual(main.current_user(self.request()), {'authenticated': False, 'role': None})
        with self.assertRaises(HTTPException) as denied:
            main.get_metrics(self.request())
        self.assertEqual(denied.exception.status_code, 401)

        user_request, response = self.signed_in_request('user')
        cookie = response.headers['set-cookie'].lower()
        self.assertIn('httponly', cookie)
        self.assertIn('samesite=strict', cookie)
        self.assertIn('secure', cookie)
        self.assertEqual(main.current_user(user_request)['role'], 'user')
        with self.assertRaises(HTTPException) as forbidden:
            main.get_metrics(user_request)
        self.assertEqual(forbidden.exception.status_code, 403)

        logout_response = Response()
        main.logout(user_request, logout_response)
        self.assertIn('max-age=0', logout_response.headers['set-cookie'].lower())
        with self.assertRaises(HTTPException) as revoked:
            main.get_metrics(user_request)
        self.assertEqual(revoked.exception.status_code, 401)

    def test_login_failure_throttles_and_recovers(self):
        from backend import main
        from backend.security import LoginFailureTracker
        tracker = LoginFailureTracker()
        original = main.login_failures
        main.login_failures = tracker
        try:
            request = self.request()
            with self.assertRaises(HTTPException) as rejected:
                main.login(main.LoginInput(role='user', password='wrong-password'), request, Response())
            self.assertEqual(rejected.exception.status_code, 401)
            self.assertGreater(tracker.check('testclient', 'user'), 0)
            with self.assertRaises(HTTPException) as limited:
                main.login(main.LoginInput(role='user', password='another-wrong-password'), request, Response())
            self.assertEqual(limited.exception.status_code, 429)
            self.assertNotIn('password', limited.exception.detail.casefold())
            tracker.succeed('testclient', 'user')
            self.assertEqual(tracker.check('testclient', 'user'), 0)
        finally:
            main.login_failures = original

    def test_security_settings_reject_short_or_reused_credentials(self):
        from backend.settings import validate_security_settings
        with patch.dict(os.environ, {
            'IDS_USER_PASSWORD': 'short', 'IDS_ADMIN_PASSWORD': 'different-long-password',
            'IDS_SESSION_SECRET': 'x' * 40,
        }):
            with self.assertRaises(RuntimeError):
                validate_security_settings()
        with patch.dict(os.environ, {
            'IDS_USER_PASSWORD': 'same-long-password', 'IDS_ADMIN_PASSWORD': 'same-long-password',
            'IDS_SESSION_SECRET': 'x' * 40,
        }):
            with self.assertRaises(RuntimeError):
                validate_security_settings()
        with patch.dict(os.environ, {
            'IDS_USER_PASSWORD': 'replace-with-a-private-user-password',
            'IDS_ADMIN_PASSWORD': 'different-long-password', 'IDS_SESSION_SECRET': 'x' * 40,
        }):
            with self.assertRaises(RuntimeError):
                validate_security_settings()

    def test_asgi_security_middleware_headers_body_limit_and_rate_limit(self):
        from backend.security import ApiSecurityMiddleware, WindowLimiter

        async def call(app, path='/api/status', method='GET', headers=(), body=b'', client='198.51.100.8'):
            messages = []
            delivered = False
            async def receive():
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {'type': 'http.request', 'body': body, 'more_body': False}
                return {'type': 'http.disconnect'}
            async def send(message):
                messages.append(message)
            scope = {
                'type': 'http', 'asgi': {'version': '3.0'}, 'http_version': '1.1',
                'method': method, 'scheme': 'http', 'path': path, 'raw_path': path.encode(),
                'query_string': b'', 'headers': list(headers), 'client': (client, 1234),
                'server': ('testserver', 80),
            }
            await app(scope, receive, send)
            start = next(message for message in messages if message['type'] == 'http.response.start')
            return start['status'], dict(start['headers'])

        middleware = self.app
        status, headers = asyncio.run(call(middleware))
        self.assertEqual(status, 200)
        self.assertEqual(headers[b'x-frame-options'], b'DENY')
        self.assertEqual(headers[b'x-content-type-options'], b'nosniff')
        self.assertEqual(asyncio.run(call(middleware, path='/api/metrics'))[0], 401)

        login_body = b'{"role":"user","password":"test-user-password-only"}'
        status, headers = asyncio.run(call(
            middleware, path='/api/auth/login', method='POST',
            headers=((b'content-type', b'application/json'),
                     (b'content-length', str(len(login_body)).encode())),
            body=login_body,
        ))
        self.assertEqual(status, 200)
        self.assertIn(b'set-cookie', headers)

        status, _ = asyncio.run(call(middleware, method='POST', body=b'x' * (ApiSecurityMiddleware.MAX_REQUEST_BYTES + 1)))
        self.assertEqual(status, 413)

        status, _ = asyncio.run(call(
            middleware, method='POST',
            headers=((b'content-length', str(ApiSecurityMiddleware.MAX_REQUEST_BYTES + 1).encode()),),
        ))
        self.assertEqual(status, 413)

        previous = ApiSecurityMiddleware.GENERAL_LIMIT
        ApiSecurityMiddleware.GENERAL_LIMIT = WindowLimiter(1, 60)
        try:
            self.assertEqual(asyncio.run(call(middleware, client='198.51.100.9'))[0], 200)
            self.assertEqual(asyncio.run(call(middleware, client='198.51.100.9'))[0], 429)
        finally:
            ApiSecurityMiddleware.GENERAL_LIMIT = previous

        slots = ApiSecurityMiddleware.EXPENSIVE_REQUESTS
        slots.acquire()
        slots.acquire()
        try:
            self.assertEqual(asyncio.run(call(middleware, path='/api/analyze'))[0], 503)
        finally:
            slots.release()
            slots.release()

    def test_training_requires_confirmation_before_overwrite(self):
        from backend import main
        request, _ = self.signed_in_request('admin')
        with patch.object(main.os.path, 'isfile', return_value=True):
            with self.assertRaises(HTTPException) as conflict:
                main.trigger_training(main.TrainInput(), request)
        self.assertEqual(conflict.exception.status_code, 409)
        with (patch.object(main.os.path, 'isfile', return_value=False),
              patch.object(main, 'train_ids_model', return_value=(None, {'accuracy': 0.5}))):
            result = main.trigger_training(main.TrainInput(confirm_overwrite=True), request)
        self.assertTrue(result['success'])

    def test_csv_validation_and_prediction_handler(self):
        from backend import main
        from backend.data_handler import FEATURE_COLUMNS
        request, _ = self.signed_in_request('user')
        with self.assertRaises(HTTPException) as invalid:
            main.analyze_csv(main.CSVUploadInput(csv_text='wrong,headers\n1,2'), request)
        self.assertEqual(invalid.exception.status_code, 400)
        with self.assertRaises(HTTPException) as too_large:
            main.analyze_csv(main.CSVUploadInput(csv_text='x' * (5 * 1024 * 1024 + 1)), request)
        self.assertEqual(too_large.exception.status_code, 413)
        malformed = main.CSVUploadInput(csv_text=','.join(FEATURE_COLUMNS) + '\n"unterminated')
        with self.assertRaises(HTTPException) as malformed_csv:
            main.analyze_csv(malformed, request)
        self.assertEqual(malformed_csv.exception.status_code, 400)
        extreme = main.CSVUploadInput(
            csv_text=','.join(FEATURE_COLUMNS) + '\n' + ','.join(['1e99'] * len(FEATURE_COLUMNS))
        )
        result = main.analyze_csv(extreme, request)
        self.assertIn('error', result['rows'][0])
        flow = {feature: 1 for feature in FEATURE_COLUMNS}
        flow[FEATURE_COLUMNS[0]] = 1e99
        with patch.object(main.os.path, 'exists', return_value=True):
            with self.assertRaises(HTTPException) as invalid_flow:
                main.analyze_flow(flow, request)
        self.assertEqual(invalid_flow.exception.status_code, 400)

        # Traffic rows contain the model features plus presentation fields and
        # the previous prediction. The frontend strips those before analysis.
        from backend.sniff_handler import global_sniffer
        captured = global_sniffer._compile_flow_features(
            ('192.168.1.20', 51515, '192.168.1.10', 443, 'TCP'),
            [
                {'time': 1.0, 'is_fwd': True, 'len': 60, 'header_len': 40},
                {'time': 1.01, 'is_fwd': False, 'len': 120, 'header_len': 40},
            ],
        )
        captured.update({
            'Prediction': 'BENIGN', 'Verdict': 'LIKELY_BENIGN', 'Confidence': 0.99,
            'Probabilities': {'BENIGN': 0.99}, 'AnomalyScore': 0.2, 'AnomalyFlag': False,
        })
        analysis_payload = {feature: captured[feature] for feature in FEATURE_COLUMNS}
        self.assertEqual(list(analysis_payload), FEATURE_COLUMNS)
        self.assertTrue(all(isinstance(value, (int, float)) for value in analysis_payload.values()))
        self.assertGreater(len(captured), len(FEATURE_COLUMNS) + 8)
        with (patch.object(main.os.path, 'exists', return_value=True),
              patch.object(main, 'preprocess_single_flow', return_value=(object(), object())),
              patch.object(main, 'fuse_prediction', return_value={
                  'prediction': 'BENIGN', 'verdict': 'LIKELY_BENIGN',
                  'probabilities': {'BENIGN': 1.0}, 'anomaly_flag': False,
                  'anomaly_score': 0.2, 'anomaly_threshold': 0.0,
              })):
            analyzed = main.analyze_flow(analysis_payload, request)
        self.assertEqual(analyzed['prediction'], 'BENIGN')
        self.assertEqual(analyzed['verdict'], 'LIKELY_BENIGN')

        csv_text = ','.join(FEATURE_COLUMNS) + '\n' + ','.join(['1'] * len(FEATURE_COLUMNS))
        with (patch.object(main, 'preprocess_single_flow', return_value=(object(), object())),
              patch.object(main, 'fuse_prediction', return_value={
                  'prediction': 'BENIGN', 'verdict': 'LIKELY_BENIGN', 'probabilities': {'BENIGN': 1.0}
              })):
            result = main.analyze_csv(main.CSVUploadInput(csv_text=csv_text), request)
        self.assertEqual(result['rows'][0]['prediction'], 'BENIGN')

    def test_shap_route_and_live_monitor_start_stop(self):
        from backend import main
        admin_request, _ = self.signed_in_request('admin')
        with patch.object(main, 'global_shap_importance', return_value={'importance': []}):
            self.assertEqual(main.get_global_shap(admin_request), {'importance': []})
        with (patch.object(main.global_sniffer, 'start'), patch.object(main.global_sniffer, 'stop')):
            self.assertTrue(main.start_sniffer(admin_request)['success'])
            self.assertTrue(main.stop_sniffer(admin_request)['success'])

    def test_research_upload_rejects_non_csv_filename(self):
        from backend import main
        from fastapi import UploadFile
        admin_request, _ = self.signed_in_request('admin')
        upload = UploadFile(filename='../../not-a-csv.txt', file=BytesIO(b'not csv'))
        with self.assertRaises(HTTPException) as invalid:
            main.run_uploaded_loafo(admin_request, dataset='CICIDS2017',
                                    max_attack_rows=10, file=upload)
        self.assertEqual(invalid.exception.status_code, 400)
        oversized = UploadFile(
            filename='large.csv', file=BytesIO(b'x' * (25 * 1024 * 1024 + 1))
        )
        with self.assertRaises(HTTPException) as too_large:
            main.run_uploaded_loafo(admin_request, dataset='CICIDS2017',
                                    max_attack_rows=10, file=oversized)
        self.assertEqual(too_large.exception.status_code, 413)


if __name__ == '__main__':
    unittest.main()
