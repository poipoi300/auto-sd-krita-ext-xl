"""Exercise the production XOR middleware against a synthetic typed route."""

import importlib
import json
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

from tests.test_backend_issue11 import _install_minimal_runtime_stubs


class XorBodyMiddlewareTests(unittest.TestCase):
    def test_typed_request_body_with_and_without_xor(self):
        try:
            from fastapi import FastAPI
            from fastapi.testclient import TestClient
            from pydantic import BaseModel
        except ImportError:
            self.skipTest("real fastapi/httpx not installed in stdlib test env")

        class Payload(BaseModel):
            message: str

        # Import the real middleware without backend.__init__ loading diffusion routes.
        backend = types.ModuleType("backend")
        backend.__path__ = [str(Path(__file__).resolve().parents[1] / "backend")]
        with mock.patch.dict(sys.modules, {"backend": backend}):
            _install_minimal_runtime_stubs()
            middleware = importlib.import_module("backend.middleware")

        app = FastAPI()
        app.add_middleware(middleware.XorBodyMiddleware)

        @app.post("/echo")
        def echo(payload: Payload):
            return {"echo": payload.message}

        key = b"fixture-key"
        xor = middleware.bytewise_xor
        cases = [({"message": "Synthetic Krita body"}, 200), ({}, 422)]
        with mock.patch.object(middleware, "get_encrypt_key", return_value=key), TestClient(app) as client:
            for encrypted in (False, True):
                for payload, status in cases:
                    with self.subTest(encrypted=encrypted, expected_status=status):
                        body = json.dumps(payload).encode("utf-8")
                        headers = {"Content-Type": "application/json"}
                        if encrypted:
                            headers["X-Encrypted-Body"] = "XOR"
                            body = xor(body, key)

                        response = client.post("/echo", content=body, headers=headers)
                        self.assertEqual(response.status_code, status)
                        self.assertEqual(response.headers.get("X-Encrypted-Body"), headers.get("X-Encrypted-Body"))
                        result = json.loads(xor(response.content, key) if encrypted else response.content)
                        if status == 200:
                            self.assertEqual(result, {"echo": payload["message"]})
                        else:
                            self.assertEqual(result["detail"][0]["loc"], ["body", "message"])
