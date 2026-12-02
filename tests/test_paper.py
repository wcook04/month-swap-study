"""Reader-facing regression checks on the shipped PDF."""

from pathlib import Path
from shutil import which
import re
import subprocess
import unittest
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(which("pdftotext") and which("pdfinfo"), "Poppler is required to measure PDF text")
class PaperLayoutTest(unittest.TestCase):
    def test_both_manuscripts_resolve_all_citations(self):
        for name in ("month-swaps", "late-edits"):
            with self.subTest(manuscript=name):
                body = (ROOT / "paper" / (name + ".tex")).read_text()
                bibliography = (ROOT / "paper/references.tex").read_text() if name == "month-swaps" else body
                entries = re.findall(r"\\bibitem\{([^}]+)\}", bibliography)
                citations = re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", body)
                self.assertEqual(len(entries), len(set(entries)))
                self.assertEqual(set(entries), {key for group in citations for key in group.split(",")})
                rendered = subprocess.check_output(["pdftotext", ROOT / "paper" / (name + ".pdf"), "-"], text=True)
                self.assertNotIn("[?]", rendered)

    def test_public_papers_link_reader_tables_and_label_the_geometry(self):
        pdf = ROOT / "paper/month-swaps.pdf"
        urls = subprocess.check_output(["pdfinfo", "-url", pdf], text=True)
        for filename in ("results/weekday-row-predictions.csv", "results/weekday-source-errors.csv",
                         "results/cue-cache.csv", "results/weekday-cache-readouts.csv", "results/month-conflict-groups.csv", "REPRODUCE.md"):
            self.assertIn(filename, urls)
        supplement = ROOT / "paper/late-edits.pdf"
        supplement_urls = subprocess.check_output(["pdfinfo", "-url", supplement], text=True)
        self.assertIn("data/alternative-doses.csv", supplement_urls)
        tree = ElementTree.fromstring(subprocess.check_output(["pdftotext", "-bbox-layout", supplement, "-"]))
        for page in tree.findall(".//{*}page"):
            lines = page.findall(".//{*}line")
            label = lambda line: " ".join(w.text or "" for w in line.findall("{*}word"))
            heading = next((line for line in lines if label(line) == "Lens direction"), None)
            if heading is not None:
                edited = [line for line in lines if label(line) == "Edited"]
                self.assertEqual(len(edited), 2)
                self.assertGreater(min(float(l.get("yMin")) for l in edited) - float(heading.get("yMax")), 4)
                return
        self.fail("Could not locate the equal-length geometry figure")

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
