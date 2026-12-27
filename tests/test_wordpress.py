"""Run the actual export and packaging commands without using a prior runs/."""
import base64
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EXPORT = ("-m", "utvc.parametric_web")
PACKAGE = ("wordpress/package.py", "--moments")
PLUGIN = "utvc-studio/"
HTML = PLUGIN + "assets/studio.html"


def cli(*args, ok=True):
    result = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True,
                            encoding="utf-8", errors="replace", timeout=90)
    if (result.returncode == 0) != ok:
        raise AssertionError(f"Unexpected exit {result.returncode} for {args!r}\n{result.stderr}")
    return result


class WordPressBuildTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "UTVC 測試" / "runs"
        self.model = self.folder / "moments.json"
        self.zip = self.folder / "new dist" / "utvc-studio.zip"

    def check_plugin(self, data):
        with zipfile.ZipFile(self.zip) as z:
            self.assertIsNone(z.testzip())
            self.assertCountEqual(z.namelist(), [
                PLUGIN + "README_zhTW.md", PLUGIN + "assets/frame.js",
                HTML, PLUGIN + "utvc-studio.php"])
            html = z.read(HTML).decode("utf-8")
            for name in set(z.namelist()) - {HTML}:
                self.assertEqual(z.read(name), (ROOT / "wordpress" / name).read_bytes())
        scripts = re.findall(r"<script>(.*?)</script>", html, re.S)
        self.assertEqual(len(scripts), 1)
        digest = base64.b64encode(hashlib.sha256(scripts[0].encode()).digest()).decode()
        self.assertEqual(re.findall(r"script-src 'sha256-([^']+)'", html), [digest])
        payloads = re.findall(r"^const nnWeights=(.*);$", scripts[0], re.M)
        self.assertEqual(len(payloads), 1)
        self.assertEqual(json.loads(payloads[0]), data)

    def test_clean_and_repeat_build(self):
        self.assertFalse(self.folder.exists())
        cli(*EXPORT, self.model)
        data = json.loads(self.model.read_text(encoding="utf-8"))
        self.assertEqual(data["id"], "utvc-dpinn-0.1")
        cli(*PACKAGE, self.model, "--out", self.zip)
        self.check_plugin(data)
        # Change a coefficient so simply copying the shipped HTML cannot pass.
        data["bias"][0] += 0.25
        self.model.write_text(json.dumps(data), encoding="utf-8")
        cli(*PACKAGE, self.model, "--out", self.zip)
        self.check_plugin(data)
        cli(*EXPORT, self.model, "--weights", "examples/parametric/weights.npz")
        self.assertNotEqual(json.loads(self.model.read_text(encoding="utf-8")), data)

    def test_missing_weights_leave_no_artifacts(self):
        cli(*EXPORT, self.model, "--weights", self.folder / "missing.npz", ok=False)
        self.assertFalse(self.folder.exists())

    def test_bad_projection_cannot_replace_previous_zip(self):
        self.zip.parent.mkdir(parents=True)
        self.zip.write_bytes(b"previous")
        self.model.write_text('{"id":"utvc-dpinn-0.1"}', encoding="utf-8")
        cli(*PACKAGE, self.model, "--out", self.zip, ok=False)
        self.assertEqual(self.zip.read_bytes(), b"previous")

    def test_blocked_directory_is_not_treated_as_success(self):
        self.folder.parent.mkdir()
        self.folder.write_bytes(b"keep")
        cli(*EXPORT, self.model, ok=False)
        self.assertEqual(self.folder.read_bytes(), b"keep")

    def test_crc_failure_preserves_last_good_file(self):
        from wordpress import package
        cli(*EXPORT, self.model)
        self.zip.parent.mkdir()
        self.zip.write_bytes(b"previous")
        with patch.object(sys, "argv", ["package.py", "--moments", str(self.model),
                                        "--out", str(self.zip)]), \
             patch.object(zipfile.ZipFile, "testzip", return_value=HTML):
            with self.assertRaises(zipfile.BadZipFile):
                package.main()
        self.assertEqual(self.zip.read_bytes(), b"previous")
        self.assertEqual(list(self.zip.parent.iterdir()), [self.zip])
