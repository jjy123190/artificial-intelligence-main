"""Updated website files must invalidate service reuse without hashing user data."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch
import os
import subprocess

from fastapi.testclient import TestClient
from backend.api import create_app
from backend.runtime_revision import runtime_revision

ROOT = Path(__file__).resolve().parents[1]


class WebRuntimeRevisionTests(TestCase):
    def fixture(self, root):
        for relative, content in {
            "main.py": "entry", "backend/api.py": "api", "backend/实验.py": "中文",
            "core/model.py": "model", "experiments/lab04/predict.py": "predict",
            "web/dist/index.html": "assets-v1", "outputs/result.json": "results",
            ".state/session.json": "session",
        }.items():
            p = root / relative
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")

    def test_backend_and_frontend_build_invalidate_but_runtime_data_does_not(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            initial = runtime_revision(root)
            (root / "outputs/result.json").write_text("different results")
            (root / ".state/session.json").write_text("different session")
            self.assertEqual(runtime_revision(root), initial)
            for relative in ("backend/api.py", "web/dist/index.html", "experiments/lab04/predict.py"):
                before = runtime_revision(root)
                (root / relative).write_text("updated")
                self.assertNotEqual(runtime_revision(root), before, relative)

    def test_health_reports_loaded_revision_until_service_restarts(self):
        with patch("backend.runtime_revision.runtime_revision", return_value="initial-code") as revision:
            app = create_app()
            revision.return_value = "changed-on-disk"
            with TestClient(app) as client:
                self.assertEqual(client.get("/api/health").json()["runtime_revision"], "initial-code")
            with TestClient(create_app()) as client:
                self.assertEqual(client.get("/api/health").json()["runtime_revision"], "changed-on-disk")

    @skipUnless(os.name == "nt", "Windows launcher")
    def test_powershell_and_python_compute_identical_content_fingerprints(self):
        with TemporaryDirectory(prefix="website_runtime_") as directory:
            root = Path(directory)
            self.fixture(root)
            script = str(ROOT / "scripts/web_runtime.ps1").replace("'", "''")
            quoted_root = str(root).replace("'", "''")
            result = subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                 ". '" + script + "'\nGet-WebRuntimeRevision -Root '" + quoted_root + "'"],
                check=True, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(result.stdout.strip(), runtime_revision(root))
