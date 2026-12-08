import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "preflight_environment.py"
SPEC = importlib.util.spec_from_file_location("preflight_environment", SCRIPT)
preflight = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(preflight)


class PreflightTests(unittest.TestCase):
    def test_report_has_stable_schema_when_gpu_is_absent(self):
        with mock.patch.object(preflight, "_torch_info", return_value={"status": "not_installed", "cuda_available": None, "gpus": []}), \
             mock.patch.object(preflight, "_nvidia_smi", return_value={"status": "unavailable", "reason": "not_found"}):
            report = preflight.collect_report()
        self.assertEqual(report["schema_version"], 1)
        self.assertEqual(report["checkpoint"], {"status": "not_provided"})
        self.assertIsNone(report["torch"]["cuda_available"])
        json.dumps(report)

    def test_checkpoint_probe_only_reports_explicit_directory_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "local-model"
            checkpoint.mkdir()
            (checkpoint / "config.json").write_text("{}", encoding="utf-8")
            result = preflight._checkpoint_info(str(checkpoint))
        self.assertEqual(result["status"], "available")
        self.assertTrue(result["marker_files"]["config.json"])
        self.assertFalse(result["weights_loaded"])
        self.assertNotIn("path", result)

    def test_checkpoint_invalid_and_missing_paths_are_reported(self):
        self.assertEqual(preflight._checkpoint_info("/path/that/does/not/exist")["status"], "not_found")
        with tempfile.NamedTemporaryFile() as file:
            self.assertEqual(preflight._checkpoint_info(file.name)["status"], "invalid_path")

    def test_nvidia_smi_timeout_is_controlled(self):
        with mock.patch.object(preflight.shutil, "which", return_value="nvidia-smi"), \
             mock.patch.object(preflight.subprocess, "run", side_effect=subprocess.TimeoutExpired("nvidia-smi", 3)):
            self.assertEqual(preflight._nvidia_smi(), {"status": "unavailable", "reason": "timeout"})

    def test_missing_package_is_reported_without_failing_probe(self):
        with mock.patch.object(preflight.importlib.metadata, "version", side_effect=preflight.importlib.metadata.PackageNotFoundError):
            packages = preflight._package_versions()
        self.assertTrue(all(item["status"] == "not_installed" for item in packages.values()))

    def test_preflight_checks_current_runtime_not_superseded_ui_stack(self):
        self.assertIn("PySide6", preflight.PACKAGE_NAMES)
        self.assertIn("langgraph", preflight.PACKAGE_NAMES)
        self.assertIn("bitsandbytes", preflight.PACKAGE_NAMES)
        self.assertNotIn("streamlit", preflight.PACKAGE_NAMES)
        self.assertNotIn("SQLAlchemy", preflight.PACKAGE_NAMES)


if __name__ == "__main__":
    unittest.main()
