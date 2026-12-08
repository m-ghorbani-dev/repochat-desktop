"""خواندن غیرهمزمان سنجه‌های سیستم برای داشبورد."""

from __future__ import annotations

import time
from typing import Any

import psutil
from PySide6.QtCore import QThread, Signal


class TelemetryWorker(QThread):
    """خواندن مستقل RAM، حافظهٔ process و GPU/VRAM."""

    telemetry_ready = Signal(dict)

    def run(self) -> None:
        process = psutil.Process()
        pynvml, handle, gpu_available, gpu_reason = self._initialize_gpu()

        while not self.isInterruptionRequested():
            data: dict[str, Any] = {}

            try:
                memory = psutil.virtual_memory()
                data["ram_total"] = memory.total
                data["ram_available"] = memory.available
            except Exception:
                data["ram_error"] = "خواندن حافظهٔ سیستم ناموفق بود."

            try:
                data["process_rss"] = process.memory_info().rss
            except Exception:
                data["process_error"] = "خواندن حافظهٔ process ناموفق بود."

            if gpu_available and pynvml is not None and handle is not None:
                try:
                    utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    gpu_memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    data.update(
                        gpu_available=True,
                        gpu_utilization=utilization.gpu,
                        gpu_memory_used=gpu_memory.used,
                        gpu_memory_total=gpu_memory.total,
                    )
                except Exception:
                    data.update(
                        gpu_available=False,
                        gpu_reason="خواندن سنجه‌های GPU ناموفق بود.",
                    )
            else:
                data.update(gpu_available=False, gpu_reason=gpu_reason)

            self.telemetry_ready.emit(data)

            # خواب قابل‌توقف تا زمان بستن برنامه، thread را معطل نکند.
            for _ in range(10):
                if self.isInterruptionRequested():
                    break
                time.sleep(0.1)

        if pynvml is not None:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass

    @staticmethod
    def _initialize_gpu() -> tuple[Any, Any, bool, str]:
        try:
            import pynvml

            pynvml.nvmlInit()
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            except Exception:
                return pynvml, None, False, "GPU یا درایور NVIDIA در دسترس نیست."
            return pynvml, handle, True, ""
        except Exception:
            return None, None, False, "NVML یا درایور NVIDIA در دسترس نیست."