"""GPU VRAM probing contracts with isolated lazy pynvml import."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class GpuMemoryProbe(Protocol):
    """Device-wide GPU memory probe contract."""

    def used_vram_mb(self) -> int: ...

    def total_vram_mb(self) -> int: ...


class NullGpuProbe:
    """Deterministic CPU/test probe reporting configurable static VRAM usage."""

    def __init__(self, *, total_mb: int = 8151, used_mb: int = 0) -> None:
        if isinstance(total_mb, bool) or total_mb <= 0:
            raise ValueError(f"total_mb must be positive int, got {total_mb!r}")
        if isinstance(used_mb, bool) or used_mb < 0:
            raise ValueError(f"used_mb must be non-negative int, got {used_mb!r}")
        self._total_mb = total_mb
        self._used_mb = used_mb

    def set_used_mb(self, used_mb: int) -> None:
        if isinstance(used_mb, bool) or used_mb < 0:
            raise ValueError(f"used_mb must be non-negative int, got {used_mb!r}")
        self._used_mb = used_mb

    def used_vram_mb(self) -> int:
        return self._used_mb

    def total_vram_mb(self) -> int:
        return self._total_mb


class NvmlGpuProbe:
    """NVML-backed physical GPU probe with lazy pynvml import and safe fallback."""

    def __init__(self, device_index: int = 0, *, fallback_total_mb: int = 8151) -> None:
        if isinstance(device_index, bool) or device_index < 0:
            raise ValueError(f"device_index must be >= 0, got {device_index!r}")
        self._device_index = device_index
        self._fallback_total_mb = fallback_total_mb
        self._initialized = False

    def _get_mem_info(self) -> tuple[int, int] | None:
        try:
            import pynvml

            if not self._initialized:
                pynvml.nvmlInit()
                self._initialized = True
            handle = pynvml.nvmlDeviceGetHandleByIndex(self._device_index)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            mib = 1024 * 1024
            return int(info.used // mib), int(info.total // mib)
        except Exception:
            return None

    def used_vram_mb(self) -> int:
        info = self._get_mem_info()
        return info[0] if info is not None else 0

    def total_vram_mb(self) -> int:
        info = self._get_mem_info()
        return info[1] if info is not None else self._fallback_total_mb
