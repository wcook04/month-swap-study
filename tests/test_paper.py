"""Reader-facing regression checks on the shipped PDF."""

from pathlib import Path
from shutil import which
import subprocess
import unittest
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(which("pdftotext") and which("pdfinfo"), "Poppler is required to measure PDF text")
class PaperLayoutTest(unittest.TestCase):
    def test_disclosure_and_protocol_labels_in_reader_pdf(self):
        xml = subprocess.check_output(["pdftotext", "-bbox-layout", ROOT / "paper/month-swaps.pdf", "-"])
        pages = ElementTree.fromstring(xml).findall(".//{*}page")
        self.assertIn("disclosure.", [w.text for w in pages[0].findall(".//{*}word")])
        self.assertIn("late-edits.pdf", subprocess.check_output(["pdfinfo", "-url", ROOT / "paper/month-swaps.pdf"], text=True))
        supplement = subprocess.check_output(["pdftotext", "-bbox-layout", ROOT / "paper/late-edits.pdf", "-"])
        for page in ElementTree.fromstring(supplement).findall(".//{*}page"):
            lines = {" ".join(w.text or "" for w in line.findall("{*}word")): line
                     for line in page.findall(".//{*}line")}
            heading = next((line for text, line in lines.items() if text.endswith("What the angle changes")), None)
            if heading is None:
                continue
            bottom = float(heading.get("yMax"))
            for label in ("Mirror 30", "Fitted 0", "Chosen 330"):
                line, = [line for text, line in lines.items() if text.startswith(label)]
                self.assertGreater(float(line.get("yMin")) - bottom, 8, label)
                bottom = float(line.get("yMax"))
            return
        self.fail("The model intervention diagram is missing from the late-edit supplement")
