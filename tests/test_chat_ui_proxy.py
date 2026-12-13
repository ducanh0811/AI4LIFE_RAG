import threading
from http.server import ThreadingHTTPServer

import httpx

from chat_ui.server import make_handler


def test_proxy_reuses_injected_client_and_preserves_upstream_contract():
    seen = []
    bodies = [b'{"message":"first","thinking":true}', b'{"message":"second"}']

    def upstream(request):
        seen.append(request)
        if request.method == "GET":
            return httpx.Response(503, json={"status": "warming"})
        if len(seen) == 2:
            return httpx.Response(201, content=b'{"answer":"A"}', headers={"content-type": "application/json"})
        return httpx.Response(429, content=b'{"detail":"busy"}', headers={"content-type": "application/problem+json"})

    with httpx.Client(transport=httpx.MockTransport(upstream)) as shared_client:
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler("http://backend.test", shared_client))
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}", trust_env=False) as browser:
                health = browser.get("/api/health")
                assert health.status_code == 503
                assert health.json() == {"status": "warming", "api_base": "http://backend.test"}
                first = browser.post("/api/chat", content=bodies[0])
                second = browser.post("/api/chat", content=bodies[1])
                assert first.status_code == 201
                assert first.content == b'{"answer":"A"}'
                assert first.headers["content-type"] == "application/json"
                assert second.status_code == 429
                assert second.content == b'{"detail":"busy"}'
                assert second.headers["content-type"] == "application/problem+json"
            assert not shared_client.is_closed
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
    assert not thread.is_alive()
    assert [(request.method, request.url.path) for request in seen] == [
        ("GET", "/health/ready"), ("POST", "/v1/chat/agentic"), ("POST", "/v1/chat/agentic"),
    ]
    assert [request.content for request in seen[1:]] == bodies
    assert all(request.headers["content-type"] == "application/json" for request in seen[1:])
    assert seen[0].extensions["timeout"] == dict.fromkeys(("connect", "read", "write", "pool"), 5.0)
    assert all(request.extensions["timeout"] == dict.fromkeys(("connect", "read", "write", "pool"), 180.0) for request in seen[1:])
