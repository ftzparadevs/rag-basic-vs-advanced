import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from ragbench.retrievers import BM25, ChatClient, Rerank


def test_bm25_finds_stemmed_match():
    r = BM25()
    r.index(["1", "2"], ["Cats are running fast", "Quantum chromodynamics of gluons"])
    assert r.search("cat runs", 2)[0][0] == "1"


class _FakeFirstStage:
    name = "fake"

    def index(self, doc_ids, docs):
        pass

    def search(self, query, k):
        return [(f"d{i}", 1.0 / (i + 1)) for i in range(k)]


class _FakeCrossEncoder:
    def rerank(self, query, docs, batch_size=64):
        return [float(len(d)) for d in docs]  # longer text = more relevant


def test_rerank_reorders_head_and_keeps_tail_below():
    r = Rerank.__new__(Rerank)
    r.first_stage, r.candidates, r._model = _FakeFirstStage(), 3, _FakeCrossEncoder()
    r.index([f"d{i}" for i in range(5)], ["a", "aaa", "aa", "aaaa", "aaaaa"])
    ids = [d for d, _ in r.search("q", 5)]
    assert ids[:3] == ["d1", "d2", "d0"]  # head reordered by cross-encoder
    assert ids[3:] == ["d3", "d4"]  # tail keeps first-stage order, below the head


def test_chat_client_sends_openai_request_and_counts_tokens():
    seen = {}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["auth"] = self.headers["Authorization"]
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            out = json.dumps({"choices": [{"message": {"content": "passage"}}],
                              "usage": {"prompt_tokens": 7, "completion_tokens": 3}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    c = ChatClient(f"http://127.0.0.1:{srv.server_port}/v1", "k", "smart")
    assert c.complete("hi") == "passage"
    srv.shutdown()
    assert seen["auth"] == "Bearer k" and seen["body"]["temperature"] == 0
    assert (c.prompt_tokens, c.completion_tokens) == (7, 3)
