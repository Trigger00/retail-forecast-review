import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from forecast.curve import change, draw
from forecast.models import ROOT
from forecast.report import build
from forecast.verify import verify


class ReportTests(unittest.TestCase):
    def test_switch(self):
        results = json.loads((ROOT / "results/metrics.json").read_text())["test"]
        base, pick = results["mean4"], results["elastic"]
        self.assertLess(change(base, pick, 1), 0)
        self.assertAlmostEqual(change(base, pick, 2), 6.8, places=2)
        self.assertAlmostEqual(
            change(base, pick, (base["over"] - pick["over"]) / (pick["under"] - base["under"])), 0
        )

    def test_reports(self):
        with TemporaryDirectory() as tmp:
            svg = Path(tmp) / "curve.svg"
            draw(ROOT / "results", svg)
            ElementTree.parse(svg)
            html = Path(tmp) / "index.html"
            build(ROOT / "results", html)
            content = html.read_text(encoding="utf-8")
            self.assertNotIn("__ROWS__", content)
            self.assertEqual(
                len(
                    json.loads(
                        content.replace("const rows = ", "const rows=")
                        .split("const rows=")[1]
                        .split(";")[0]
                    )
                ),
                3600,
            )

    def test_reconciliation(self):
        with redirect_stdout(StringIO()):
            verify()
