import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


class DownloadRangeTest(unittest.TestCase):
    def test_inclusive_ranges_and_progress(self):
        for data in (b"a", b"abcdefgh", b"abcdefghi"):
            with self.subTest(size=len(data)), tempfile.TemporaryDirectory() as tmp:
                self.check_download(data, Path(tmp) / "output")

    def check_download(self, data, path):
        ranges = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                bounds = self.headers["Range"].split("=", 1)[1]
                start, stop = map(int, bounds.split("-"))
                ranges.append((start, stop))
                # A permissive mirror clips the request, masking an overlong range.
                stop = min(stop, len(data) - 1)
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{stop}/{len(data)}")
                self.end_headers()
                self.wfile.write(data[start : stop + 1])

        # Run the extension in a child so it cannot hold the server thread's GIL.
        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                result = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "import hf_transfer, sys; "
                        "hf_transfer.download(sys.argv[1], sys.argv[2], 2, 4, callback=print)",
                        f"http://127.0.0.1:{server.server_port}/file",
                        str(path),
                    ],
                    check=True,
                    stdout=subprocess.PIPE,
                    timeout=30,
                )
            finally:
                server.shutdown()
                thread.join()

        self.assertEqual(path.read_bytes(), data)
        self.assertEqual(ranges[0], (0, 0))  # Initial size probe.
        expected = [(i, min(i + 3, len(data) - 1)) for i in range(0, len(data), 4)]
        self.assertCountEqual(ranges[1:], expected)
        self.assertCountEqual(
            map(int, result.stdout.split()), [b - a + 1 for a, b in expected]
        )
