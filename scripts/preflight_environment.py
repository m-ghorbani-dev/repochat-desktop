#!/usr/bin/env python3
"""Read-only environment preflight for the local repository-QA application."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


PACKAGE_NAMES = (
    "PySide6",
    "psutil",
    "nvidia-ml-py",
    "langgraph",
    "torch",
    "transformers",
    "accelerate",
    "bitsandbytes",
    "sentence-transformers",
    "faiss-cpu",
    "persian-rag",
    "pypdf",
    "tree-sitter",
    "pytest",
)
CHECKPOINT_MARKERS = ("config.json", "model.safetensors", "pytorch_model.bin")


def _memory_bytes() -> dict[str, int | None]:
    """Return total and currently available system memory where discoverable."""
    if sys.platform.startswith("linux"):
        values: dict[str, int] = {}
        try:
            for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
                key, raw = line.split(":", 1)
                if key in {"MemTotal", "MemAvailable"}:
                    values[key] = int(raw.strip().split()[0]) * 1024
            return {
                "total_bytes": values.get("MemTotal"),
                "available_bytes": values.get("MemAvailable"),
            }
        except (OSError, ValueError, IndexError):
            pass
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        total = os.sysconf("SC_PHYS_PAGES") * page_size
        available_pages = os.sysconf("SC_AVPHYS_PAGES")
        return {"total_bytes": total, "available_bytes": available_pages * page_size}
    except (AttributeError, OSError, ValueError):
        return {"total_bytes": None, "available_bytes": None}


def _disk_info(path: Path) -> dict[str, Any]:
    try:
        usage = shutil.disk_usage(path)
        return {"status": "available", "free_bytes": usage.free}
    except OSError as exc:
        return {"status": "unavailable", "error_type": type(exc).__name__}


def _package_versions() -> dict[str, dict[str, str | None]]:
    result: dict[str, dict[str, str | None]] = {}
    for name in PACKAGE_NAMES:
        try:
            result[name] = {"status": "installed", "version": importlib.metadata.version(name)}
        except importlib.metadata.PackageNotFoundError:
            result[name] = {"status": "not_installed", "version": None}
        except Exception as exc:  # metadata providers can fail independently
            result[name] = {"status": "error", "version": None, "error_type": type(exc).__name__}
    return result


def _torch_info() -> dict[str, Any]:
    try:
        import torch  # Optional, deliberately imported only for the explicit probe.

        cuda_available = bool(torch.cuda.is_available())
        gpus: list[dict[str, Any]] = []
        if cuda_available:
            for index in range(torch.cuda.device_count()):
                try:
                    props = torch.cuda.get_device_properties(index)
                    gpus.append({
                        "index": index,
                        "name": str(props.name),
                        "total_memory_bytes": int(props.total_memory),
                    })
                except Exception as exc:
                    gpus.append({"index": index, "status": "error", "error_type": type(exc).__name__})
        return {
            "status": "available",
            "version": str(torch.__version__),
            "cuda_build": getattr(torch.version, "cuda", None),
            "cuda_available": cuda_available,
            "gpus": gpus,
        }
    except ModuleNotFoundError:
        return {"status": "not_installed", "version": None, "cuda_available": None, "gpus": []}
    except Exception as exc:
        return {
            "status": "error",
            "version": None,
            "cuda_available": None,
            "gpus": [],
            "error_type": type(exc).__name__,
        }


def _nvidia_smi() -> dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return {"status": "unavailable", "reason": "not_found"}
    try:
        result = subprocess.run(
            [executable, "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if result.returncode != 0:
            return {"status": "unavailable", "reason": "command_failed", "return_code": result.returncode}
        devices = []
        for line in result.stdout.splitlines():
            columns = [part.strip() for part in line.split(",")]
            if len(columns) == 4:
                devices.append({"name": columns[0], "memory_total_mib": columns[1], "memory_free_mib": columns[2], "driver_version": columns[3]})
        return {"status": "available", "devices": devices}
    except subprocess.TimeoutExpired:
        return {"status": "unavailable", "reason": "timeout"}
    except OSError as exc:
        return {"status": "unavailable", "reason": "execution_error", "error_type": type(exc).__name__}


def _checkpoint_info(raw_path: str | None) -> dict[str, Any]:
    if raw_path is None:
        return {"status": "not_provided"}
    path = Path(raw_path).expanduser()
    if not path.exists():
        return {"status": "not_found", "name": path.name}
    if not path.is_dir():
        return {"status": "invalid_path", "name": path.name, "reason": "not_a_directory"}
    try:
        present = {name: (path / name).is_file() for name in CHECKPOINT_MARKERS}
        total_bytes = sum(item.stat().st_size for item in path.iterdir() if item.is_file())
        return {
            "status": "available",
            "name": path.name,
            "top_level_file_bytes": total_bytes,
            "marker_files": present,
            "weights_loaded": False,
        }
    except OSError as exc:
        return {"status": "error", "name": path.name, "error_type": type(exc).__name__}


def collect_report(checkpoint: str | None = None) -> dict[str, Any]:
    """Collect a JSON-serializable snapshot without network or model loading."""
    cwd = Path.cwd()
    return {
        "schema_version": 1,
        "environment": {
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "os": platform.system(),
            "os_release": platform.release(),
            "architecture": platform.machine(),
            "cpu_count": os.cpu_count(),
            "memory": _memory_bytes(),
            "disk": _disk_info(cwd),
        },
        "packages": _package_versions(),
        "torch": _torch_info(),
        "nvidia_smi": _nvidia_smi(),
        "checkpoint": _checkpoint_info(checkpoint),
        "model_execution_assessment": "not_performed; hardware estimates do not guarantee runtime compatibility",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", help="Optional explicit local checkpoint directory; weights are never loaded")
    parser.add_argument("--output", type=Path, help="Optional explicit path for the JSON report")
    args = parser.parse_args(argv)
    payload = json.dumps(collect_report(args.checkpoint), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        sys.stdout.write(payload)
    else:
        try:
            args.output.expanduser().write_text(payload, encoding="utf-8")
        except OSError as exc:
            print(f"Could not write report ({type(exc).__name__}).", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
