"""Property-based and concurrency tests for VramBudgetGovernor."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from cv_edge_sdk.observability.errors import AppError
from hypothesis import given, settings
from hypothesis import strategies as st

from ov_analytics.runtime.nvml_probe import NullGpuProbe
from ov_analytics.runtime.vram_governor import TierName, VramBudgetGovernor
from ov_analytics.schemas import VramBudgetConfig


def test_governor_does_not_double_count_external_wddm_context() -> None:
    # Physical 8151 MiB, hard ceiling 6656 MiB, margin 512 -> physical ceiling 7639 MiB.
    # External desktop + CUDA context = 1300 MiB (probe reports 3500 MiB after Tier 1 2200 MiB).
    # Requesting VLM 3500 MiB: managed = 2200 + 3500 = 5700 <= 6656,
    # physical = 3500 + 3500 = 7000 <= 7639 -> MUST SUCCEED.
    probe = NullGpuProbe(total_mb=8151, used_mb=0)
    gov = VramBudgetGovernor(VramBudgetConfig(), probe=probe)

    with gov.acquire_tier("hot", 2200):
        probe.set_used_mb(3500)
        with gov.acquire_tier("vlm", 3500):
            assert gov.state == "VLM_BURST"
            assert gov.total_managed_mb == 5700


def test_governor_sheds_idle_tier_without_deadlock_and_protects_active_tier() -> None:
    gov = VramBudgetGovernor(
        VramBudgetConfig(
            physical_vram_mb=8151,
            hard_ceiling_mb=6656,
            hot_tier_mb=2200,
            mask_tier_mb=1800,
            vlm_tier_mb=3500,
        )
    )
    external_lock = threading.Lock()
    shed_calls: list[str] = []

    def shed_vlm() -> None:
        # Calling back into governor inside shed handler would deadlock if governor held self._lock!
        with external_lock:
            _ = gov.total_managed_mb
            shed_calls.append("vlm")

    gov.register_shed_handler("vlm", shed_vlm)

    # First hold hot + vlm (5700 MiB). After exiting vlm lease, vlm weights stay cached.
    with gov.acquire_tier("hot"), gov.acquire_tier("vlm"):
        assert gov.state == "VLM_BURST"

    # Now mask (1800) would push 5700 + 1800 = 7500 > 6656 -> idle vlm must be shed safely.
    with gov.acquire_tier("mask"):
        assert shed_calls == ["vlm"]
        assert gov.resident_mb_for("vlm") == 0
        assert gov.state == "MASK_ACTIVE"

    # Active tier cannot be shed while holding a lease!
    with gov.acquire_tier("mask"):
        with pytest.raises(AppError) as exc_info, gov.acquire_tier("vlm"):
            pass
        assert exc_info.value.code_str == "CV_VRAM_001"


def test_governor_oom_shedding_and_cooldown_recovery() -> None:
    now = 100.0
    gov = VramBudgetGovernor(
        VramBudgetConfig(shed_cooldown_sec=5.0),
        clock=lambda: now,
    )
    evicted: list[str] = []
    gov.register_shed_handler("vlm", lambda: evicted.append("vlm"))
    gov.register_shed_handler("mask", lambda: evicted.append("mask"))

    with gov.acquire_tier("hot"):
        pass
    with gov.acquire_tier("mask"):
        pass

    gov.record_oom_shedding(RuntimeError("CUDA out of memory"))
    assert gov.state == "SHEDDING"
    assert evicted == ["mask"]

    with pytest.raises(AppError) as exc_info, gov.acquire_tier("mask"):
        pass
    assert exc_info.value.code_str == "CV_VRAM_001"

    # Hot tier still works during SHEDDING cooldown.
    with gov.acquire_tier("hot"):
        pass

    # After cooldown elapses, governor auto-recovers back to HOT_ONLY and accepts mask again.
    now = 106.0
    assert gov.state == "HOT_ONLY"
    with gov.acquire_tier("mask"):
        assert gov.state == "MASK_ACTIVE"


def test_governor_oom_defers_shedding_until_active_lease_exits_and_nvml_fallback() -> None:
    from ov_analytics.runtime.nvml_probe import NvmlGpuProbe

    probe = NvmlGpuProbe(device_index=0, fallback_total_mb=8151)
    assert probe.total_vram_mb() > 0
    assert probe.used_vram_mb() >= 0

    gov = VramBudgetGovernor(VramBudgetConfig(shed_cooldown_sec=5.0))
    evicted: list[str] = []
    gov.register_shed_handler("mask", lambda: evicted.append("mask"))

    with gov.acquire_tier("mask"):
        gov.record_oom_shedding(RuntimeError("CUDA out of memory"))
        # Must NOT shed while mask lease is active!
        assert evicted == []
        assert gov.resident_mb_for("mask") == 1800

    # Deferred shed executes cleanly on lease exit.
    assert evicted == ["mask"]
    assert gov.resident_mb_for("mask") == 0


@given(
    ops=st.lists(
        st.tuples(
            st.sampled_from(["hot", "mask", "vlm"]),
            st.integers(min_value=0, max_value=4500),
            st.sampled_from(["acquire", "evict", "oom"]),
        ),
        min_size=1,
        max_size=40,
    )
)
@settings(max_examples=75, deadline=None)
def test_governor_managed_ceiling_invariant_hypothesis(
    ops: list[tuple[TierName, int, str]],
) -> None:
    now = 0.0
    cfg = VramBudgetConfig(
        physical_vram_mb=8151,
        hard_ceiling_mb=6656,
        driver_safety_margin_mb=512,
        shed_cooldown_sec=2.0,
    )
    gov = VramBudgetGovernor(cfg, clock=lambda: now)
    for t in ("hot", "mask", "vlm"):
        tier: TierName = t  # type: ignore[assignment]
        gov.register_shed_handler(tier, lambda: None)

    for tier, req_mb, action in ops:
        now += 0.5
        if action == "evict":
            gov.evict_tier(tier)
        elif action == "oom":
            gov.record_oom_shedding(RuntimeError("OOM"))
        else:
            try:
                with gov.acquire_tier(tier, req_mb):
                    assert gov.total_managed_mb <= cfg.hard_ceiling_mb
            except AppError as exc:
                assert exc.code_str == "CV_VRAM_001"
        assert gov.total_managed_mb <= cfg.hard_ceiling_mb


def test_governor_concurrent_threads_never_exceed_ceiling_or_deadlock() -> None:
    cfg = VramBudgetConfig()
    gov = VramBudgetGovernor(cfg)
    for t in ("mask", "vlm"):
        tier: TierName = t  # type: ignore[assignment]
        gov.register_shed_handler(tier, lambda: time.sleep(0.001))

    def worker(idx: int) -> None:
        tier: TierName = ("hot", "mask", "vlm")[idx % 3]  # type: ignore[assignment]
        for _ in range(15):
            try:
                with gov.acquire_tier(tier):
                    assert gov.total_managed_mb <= cfg.hard_ceiling_mb
                    time.sleep(0.001)
            except AppError as exc:
                assert exc.code_str == "CV_VRAM_001"

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(worker, range(12)))
    assert gov.total_managed_mb <= cfg.hard_ceiling_mb
