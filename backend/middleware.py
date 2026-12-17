from starlette.datastructures import MutableHeaders
from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .utils import bytewise_xor, get_encrypt_key


class XorBodyMiddleware:
    """Decode Krita's XOR requests and encode their responses."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request = Request(scope, receive)
        encoding = request.headers.get("X-Encrypted-Body")
        if encoding is None:
            await self.app(scope, receive, send)
            return

        assert encoding == "XOR"
        key = get_encrypt_key()
        assert key is not None, "Unable to decrypt request without key."
        body: bytes | None = bytewise_xor(await request.body(), key)

        # Replay the decoded body once at the ASGI boundary, before routing.
        async def receive_decoded() -> Message:
            nonlocal body
            if body is None:
                return await receive()
            message = {"type": "http.request", "body": body, "more_body": False}
            body = None
            return message

        async def send_encoded(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["X-Encrypted-Body"] = encoding
            elif message["type"] == "http.response.body":
                message["body"] = bytewise_xor(message.get("body", b""), key)
            await send(message)

        await self.app(scope, receive_decoded, send_encoded)
