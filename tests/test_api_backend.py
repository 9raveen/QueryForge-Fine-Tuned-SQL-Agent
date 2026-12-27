import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from sqlagent.agent import run_episodes
from sqlagent.backends import ApiBackend, QuotaExhausted, OracleBackend, Request


class Fake(BaseHTTPRequestHandler):
    """Serves the oracle's moves over the OpenAI wire protocol, after one 429 and a bad-JSON reply."""

    script: list = []
    seen: list = []
    fail_first = True
    quota = False

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.seen.append(body)
        if Fake.quota:
            body_out = b'Rate limit reached ... on requests per day (RPD): Limit 100, Used 100'
            self.send_response(429)
            self.send_header("Content-Length", str(len(body_out)))
            self.end_headers()
            self.wfile.write(body_out)
            return
        if Fake.fail_first:
            Fake.fail_first = False
            self.send_response(429)
            self.send_header("retry-after", "0")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        reply = Fake.script.pop(0) if Fake.script else {"content": "done"}
        reply = dict(reply)
        finish = reply.pop("_finish", "stop")
        msg = {"role": "assistant", **reply}
        out = json.dumps({"choices": [{"message": msg, "finish_reason": finish}], "usage": {"prompt_tokens": 7, "completion_tokens": 3}}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


@pytest.fixture
def server():
    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    Fake.script, Fake.seen, Fake.fail_first = [], [], True
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()
    srv.server_close()


def call(name, args):
    return {"content": None, "tool_calls": [{"id": "x", "type": "function", "function": {"name": name, "arguments": args}}]}


def test_wire_conversion_pairs_ids_and_stringifies_arguments(processed):
    ex = processed["val"][:1]
    (rec,) = run_episodes(ex, OracleBackend(ex, "explore"))
    wire = ApiBackend.to_wire(rec["messages"])
    calls = [m for m in wire if m.get("tool_calls")]
    results = [m for m in wire if m["role"] == "tool"]
    assert all(isinstance(c["tool_calls"][0]["function"]["arguments"], str) for c in calls)
    assert [c["tool_calls"][0]["id"] for c in calls] == [r["tool_call_id"] for r in results]


def test_api_backend_end_to_end(processed, server):
    ex = processed["val"][:1]
    gold = ex[0].gold_sql
    Fake.script = [call("list_tables", "{}"), call("final_answer", json.dumps({"sql": gold}))]
    backend = ApiBackend("groq", "m", base_url=server, api_key="k", workers=1)
    (rec,) = run_episodes(ex, backend)
    assert rec["ex"] and rec["steps"] == 2 and rec["prompt_tokens"] == 14
    assert Fake.seen[0]["tools"] and Fake.seen[-1]["messages"][-1]["role"] == "tool"  # 429 retried, history sent


def test_api_backend_failure_modes(server):
    backend = ApiBackend("groq", "m", base_url=server, api_key="k", workers=1)
    Fake.fail_first = False
    Fake.script = [{"content": "plain text"}, call("run_sql", "{not json")]
    r = Request([{"role": "user", "content": "q"}], "a", 0)
    g1, g2 = backend.generate([r], [{}])[0], backend.generate([r], [{}])[0]
    assert g1.error.startswith("no tool call found (finish_reason=stop") and "not valid JSON" in g2.error


def test_missing_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="GROQ_API_KEY"):
        ApiBackend("groq", "m")


def test_truncated_reasoning_reply_is_diagnosed_and_extra_fields_are_sent(server):
    backend = ApiBackend("groq", "m", base_url=server, api_key="k", workers=1, max_tokens=4096, extra={"reasoning_effort": "low"})
    Fake.fail_first = False
    Fake.script = [{"content": "", "_finish": "length"}]
    g = backend.generate([Request([{"role": "user", "content": "q"}], "a", 0)], [{}])[0]
    assert "finish_reason=length" in g.error and "--max-new-tokens" in g.error
    assert Fake.seen[-1]["max_tokens"] == 4096 and Fake.seen[-1]["reasoning_effort"] == "low"


def test_daily_quota_stops_the_run_instead_of_retrying(server):
    Fake.fail_first = False
    Fake.quota = True
    try:
        backend = ApiBackend("groq", "m", base_url=server, api_key="k", workers=1)
        with pytest.raises(QuotaExhausted, match="daily quota"):
            backend.generate([Request([{"role": "user", "content": "q"}], "a", 0)], [{}])
    finally:
        Fake.quota = False
    assert len(Fake.seen) == 1  # no retries
