from __future__ import annotations

import json
import math
import struct
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from kmem.embedder import HttpOpenAIEmbedder, create_embedder
from kmem.models import ModelSpec
from kmem.security import ValidationError


def _unpack(raw: bytes) -> list[float]:
    cnt = len(raw) // 4
    return list(struct.unpack(f"<{cnt}f", raw))


def test_http_openai_embedder_localhost_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_payloads: list[dict[str, object]] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_payloads.append(body)
            inputs = body["input"]
            data = []
            for idx, txt in enumerate(inputs):
                vec = [3.0, 4.0] if "tax" in txt else [0.0, 2.0]
                data.append({"index": idx, "embedding": vec})
            resp = json.dumps({"data": data}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        spec = ModelSpec(
            model_id="ollama-nomic",
            backend="openai_http",
            api_base=f"http://127.0.0.1:{port}/v1",
            remote_model="nomic-embed-text",
            dim=2,
            query_prefix="search_query: ",
            passage_prefix="search_document: ",
        )
        embedder = create_embedder(spec)
        assert isinstance(embedder, HttpOpenAIEmbedder)
        vecs = embedder.embed_texts(["tax planning", "hello"], is_query=True)
        assert len(vecs) == 2
        v0 = _unpack(vecs[0])
        assert math.isclose(math.sqrt(sum(x * x for x in v0)), 1.0, rel_tol=1e-4)
        assert math.isclose(v0[0], 0.6, rel_tol=1e-4)
        assert seen_payloads[0]["model"] == "nomic-embed-text"
        assert seen_payloads[0]["input"] == ["search_query: tax planning", "search_query: hello"]
    finally:
        server.shutdown()
        server.server_close()

    # Non-localhost URL must be blocked by default
    bad_spec = ModelSpec(
        model_id="remote-emb",
        backend="openai_http",
        api_base="https://api.example.com/v1",
        dim=2,
    )
    with pytest.raises(ValidationError, match="localhost"):
        create_embedder(bad_spec).embed_texts(["hello"])

    # CLI add-http wires config cleanly
    from kmem.cli import main

    monkeypatch.setenv("KMEM_CONFIG_PATH", str(tmp_path / "cfg" / "config.toml"))
    monkeypatch.setenv("KMEM_DB_PATH", str(tmp_path / "data" / "k.db"))
    assert (
        main(
            [
                "model",
                "add-http",
                "local-ollama",
                "--api-base",
                "http://127.0.0.1:11434/v1",
                "--dim",
                "768",
                "--remote-model",
                "nomic-embed-text",
                "--activate",
            ]
        )
        == 0
    )
