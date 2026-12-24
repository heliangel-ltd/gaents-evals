"""A redirect must never carry the API key (or the prompt) to another address: two loopback servers, one redirecting to the other."""
import http.server
import os
import pathlib
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from gaents_evals import common  # noqa: E402


class _Quiet(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass


class RedirectTest(unittest.TestCase):
    def setUp(self):
        seen = self.seen = []

        class Target(_Quiet):
            def answer(self):
                seen.append((self.command, self.headers.get("Authorization")))
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")
            do_GET = do_POST = answer
        self.target = self.serve(Target)
        test = self

        class Origin(_Quiet):
            def answer(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.send_response(test.code)
                self.send_header("Location", test.location)
                self.send_header("Content-Length", "0")
                self.end_headers()
            do_GET = do_POST = answer
        self.origin = self.serve(Origin)

    def serve(self, handler):
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return srv.server_address[1]

    def test_no_redirect_is_followed(self):
        old = os.environ.get("GAENTS_EVALS_RUNS")
        with tempfile.TemporaryDirectory() as d:
            os.environ["GAENTS_EVALS_RUNS"] = d
            try:
                for self.code in (301, 302, 303, 307, 308):
                    for self.location in (f"http://localhost:{self.target}/x", f"http://127.0.0.1:{self.origin}/loop"):
                        with self.subTest(code=self.code, location=self.location):
                            r = common.call_chat("not-a-real-key", "t", "m", [{"role": "user", "content": "hi"}], 5, retries=0,
                                                 base=f"http://127.0.0.1:{self.origin}")
                            self.assertEqual(r["status"], self.code)
            finally:
                os.environ.pop("GAENTS_EVALS_RUNS") if old is None else os.environ.update(GAENTS_EVALS_RUNS=old)
        self.assertEqual(self.seen, [])


if __name__ == "__main__":
    unittest.main()
