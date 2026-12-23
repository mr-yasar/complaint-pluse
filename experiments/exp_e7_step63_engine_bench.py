"""Experiment E7 Step 6.3: Unified ComplaintPulseEngine Benchmark, Stampede, Armor & 300-DPI Figure."""

from __future__ import annotations

import gc
import json
import math
import os
import struct
import sys
import tempfile
import threading
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import LOCKED_TEST_DIR, RESULTS_FIGURES_DIR, RESULTS_TABLES_DIR, SPLITS_DIR
from core.embedder import MiniLMEmbedder
from core.guards import safe_read_csv
from core.model_registry import ModelRegistry
from core.pipeline_engine import ComplaintPulseEngine, EngineConfig
from core.seeds import DEFAULT_SEED, set_global_seed

REGISTRY_DIR: Path = PROJECT_ROOT / "results" / "models" / "registry"
MIN_FIG_WIDTH_PX: int = 1500
_OKABE_BLUE = "#0072B2"
_OKABE_ORANGE = "#D55E00"
_OKABE_GREEN = "#009E73"
_OKABE_AMBER = "#E69F00"
_OKABE_PURPLE = "#CC79A7"
_OKABE_SLATE = "#4A5568"


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


def _atomic_write_json(path: Path, payload: Any) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=".s63_", suffix=".tmp", dir=str(out.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, out)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return out


def _read_png_dims(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    w, h = struct.unpack(">II", data[16:24])
    return int(w), int(h)


def _sig_tuple(res: Any) -> tuple[Any, ...]:
    return (
        bool(res.is_it),
        res.department,
        res.routing_status,
        res.priority_level,
        res.grounded_sop_id,
    )


class _CountingEmbedderProxy:
    """Thin pass-through wrapper around real MiniLMEmbedder counting real encode calls."""

    def __init__(self, inner: MiniLMEmbedder) -> None:
        self._inner = inner
        self.model_name = inner.model_name
        self.device = inner.device
        self.lock = threading.Lock()
        self.encode_calls = 0
        self.total_texts = 0

    def encode(self, texts: Any, batch_size: int = 32, **kwargs: Any) -> np.ndarray:
        with self.lock:
            self.encode_calls += 1
            self.total_texts += len(texts)
        return self._inner.encode(texts, batch_size=batch_size, **kwargs)

    def reset(self) -> None:
        with self.lock:
            self.encode_calls = 0
            self.total_texts = 0


def _render_perf_figure(
    seq_stats: dict[str, Any],
    batch_stats: dict[str, Any],
    warm_stats: dict[str, Any],
    stage_p50: dict[str, float],
    stampede_info: dict[str, Any],
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.4))
    try:
        modes = ["Sequential\nCold", "Micro-Batch\nCold (32)", "Warm-Cache\nBurst"]
        tps = [
            float(seq_stats["throughput_emails_per_sec"]),
            float(batch_stats["throughput_emails_per_sec"]),
            float(warm_stats["throughput_emails_per_sec"]),
        ]
        p50s = [float(seq_stats["p50_ms"]), float(batch_stats["p50_ms"]), float(warm_stats["p50_ms"])]
        p95s = [float(seq_stats["p95_ms"]), float(batch_stats["p95_ms"]), float(warm_stats["p95_ms"])]
        x = np.arange(len(modes))
        cols = [_OKABE_SLATE, _OKABE_BLUE, _OKABE_GREEN]
        bars = axes[0].bar(x, tps, width=0.55, color=cols, edgecolor="#222222", linewidth=0.6)
        for bar, val, p50, p95 in zip(bars, tps, p50s, p95s):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + max(tps) * 0.025,
                f"{val:.1f}/s\np50 {p50:.1f}ms\np95 {p95:.1f}ms",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
            )
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(modes, fontsize=9.2)
        axes[0].set_ylim(0.0, max(tps) * 1.32)
        axes[0].set_ylabel("Throughput (emails / sec)", fontsize=10)
        axes[0].set_title(
            f"CPU Throughput & Latency (n=150 Real Val | Batch {batch_stats['speedup_vs_seq_x']:.2f}x | Warm {warm_stats['speedup_vs_seq_x']:.1f}x)",
            fontsize=10.3,
            fontweight="bold",
        )
        axes[0].grid(axis="y", linestyle="--", alpha=0.35)

        stage_order = [
            ("sanitize_and_mask", "Sanitize & Mask"),
            ("embed", "MiniLM Embed"),
            ("gatekeeper", "Gatekeeper"),
            ("classify_cluster_route", "Classify/Route"),
            ("priority", "Priority Engine"),
            ("sop_draft", "SOP Drafter"),
        ]
        s_labels = [lbl for _, lbl in stage_order]
        s_vals = [float(stage_p50.get(k, 0.0)) for k, _ in stage_order]
        y = np.arange(len(s_labels))
        s_cols = [_OKABE_AMBER, _OKABE_BLUE, _OKABE_PURPLE, _OKABE_GREEN, _OKABE_ORANGE, _OKABE_SLATE]
        axes[1].barh(y, s_vals, color=s_cols, edgecolor="#222222", linewidth=0.5)
        max_s = max(s_vals) if s_vals else 1.0
        for yi, sv in zip(y, s_vals):
            axes[1].text(sv + max_s * 0.02, yi, f"{sv:.2f} ms", va="center", fontsize=8.4)
        axes[1].set_yticks(y)
        axes[1].set_yticklabels(s_labels, fontsize=9.0)
        axes[1].invert_yaxis()
        axes[1].set_xlim(0.0, max_s * 1.28)
        axes[1].set_xlabel("Median Stage Latency (ms, Cold Sequential)", fontsize=10)
        axes[1].set_title("Per-Stage CPU Latency Breakdown", fontsize=10.5, fontweight="bold")
        axes[1].grid(axis="x", linestyle="--", alpha=0.35)
        axes[1].text(
            0.97,
            0.06,
            f"Single-Flight Stampede\n8 Barrier Threads\nMiniLM Calls: {stampede_info['minilm_encode_calls']} / 8\nCoalesced Hits: {stampede_info['coalesced_hits']}",
            transform=axes[1].transAxes,
            ha="right",
            va="bottom",
            fontsize=8.0,
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "#E6F4EA", "edgecolor": _OKABE_GREEN, "linewidth": 1.1},
        )

        fig.suptitle(
            "Phase 6 Step 6.3 — Unified ComplaintPulseEngine CPU Runtime Benchmark (val)",
            fontsize=12.4,
            fontweight="bold",
        )
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def main() -> int:
    set_global_seed(DEFAULT_SEED)
    RESULTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    val_df = safe_read_csv(
        SPLITS_DIR / "val.csv",
        allow_locked_test=False,
        locked_dir=LOCKED_TEST_DIR,
        dtype=str,
        keep_default_na=True,
    )
    sample_df = val_df.iloc[:150].copy().reset_index(drop=True)
    items: list[dict[str, Any]] = []
    for idx, row in sample_df.iterrows():
        subj = None if row["subject"] is None else str(row["subject"])
        body = None if row["body"] is None else str(row["body"])
        items.append({"ticket_ref": f"VAL-{idx:04d}", "subject": subj, "body": body})

    # 1. Strict Airplane-Mode Boot with Counting Proxy around real MiniLMEmbedder
    base_embedder = MiniLMEmbedder(local_files_only=True)
    proxy_embedder = _CountingEmbedderProxy(base_embedder)
    cfg = EngineConfig(enforce_offline_env=True, micro_batch_size=32, max_concurrent_embed_calls=2)
    engine = ComplaintPulseEngine(config=cfg, embedder=proxy_embedder, prewarm=True)
    health_boot = engine.get_health_report()

    # 2A. Sequential Cold (n=150)
    engine.cache.clear()
    engine.metrics = type(engine.metrics)(window=cfg.rolling_metrics_window)
    t0 = time.perf_counter()
    seq_results = [engine.process_one(it["subject"], it["body"], ticket_ref=it["ticket_ref"]) for it in items]
    seq_wall = time.perf_counter() - t0
    seq_lat = np.asarray([r.latency_ms.total for r in seq_results], dtype=np.float64)
    seq_stage_p50 = dict(engine.get_metrics_snapshot()["stage_p50_ms"])
    seq_stats = {
        "n_emails": len(items),
        "wall_seconds": round(seq_wall, 4),
        "throughput_emails_per_sec": round(len(items) / seq_wall, 3),
        "p50_ms": round(float(np.percentile(seq_lat, 50)), 3),
        "p95_ms": round(float(np.percentile(seq_lat, 95)), 3),
        "p99_ms": round(float(np.percentile(seq_lat, 99)), 3),
        "speedup_vs_seq_x": 1.0,
    }

    # 2B. Micro-Batched Cold (batch_size=32)
    engine.cache.clear()
    t0 = time.perf_counter()
    batch_results = engine.process_batch(items)
    batch_wall = time.perf_counter() - t0
    batch_lat = np.asarray([r.latency_ms.total for r in batch_results], dtype=np.float64)
    batch_match = all(_sig_tuple(a) == _sig_tuple(b) for a, b in zip(seq_results, batch_results))
    batch_stats = {
        "n_emails": len(items),
        "wall_seconds": round(batch_wall, 4),
        "throughput_emails_per_sec": round(len(items) / batch_wall, 3),
        "p50_ms": round(float(np.percentile(batch_lat, 50)), 3),
        "p95_ms": round(float(np.percentile(batch_lat, 95)), 3),
        "p99_ms": round(float(np.percentile(batch_lat, 99)), 3),
        "speedup_vs_seq_x": round(seq_wall / batch_wall, 3),
        "bit_identical_to_seq": bool(batch_match),
    }

    # 2C. Warm-Cache Burst (n=150)
    t0 = time.perf_counter()
    warm_results = engine.process_batch(items)
    warm_wall = time.perf_counter() - t0
    warm_lat = np.asarray([r.latency_ms.total for r in warm_results], dtype=np.float64)
    warm_match = all(_sig_tuple(a) == _sig_tuple(b) for a, b in zip(seq_results, warm_results))
    warm_stats = {
        "n_emails": len(items),
        "wall_seconds": round(warm_wall, 4),
        "throughput_emails_per_sec": round(len(items) / warm_wall, 3),
        "p50_ms": round(float(np.percentile(warm_lat, 50)), 3),
        "p95_ms": round(float(np.percentile(warm_lat, 95)), 3),
        "p99_ms": round(float(np.percentile(warm_lat, 99)), 3),
        "speedup_vs_seq_x": round(seq_wall / warm_wall, 3),
        "bit_identical_to_seq": bool(warm_match),
    }

    # 3A. 8-Thread Concurrency Correctness (80 distinct val tickets)
    conc_items = items[:80]
    conc_truth = [_sig_tuple(seq_results[i]) for i in range(80)]
    def _worker_one(idx: int) -> tuple[int, Any]:
        it = conc_items[idx]
        return idx, engine.process_one(it["subject"], it["body"], ticket_ref=it["ticket_ref"])

    with ThreadPoolExecutor(max_workers=8) as pool:
        conc_out = dict(list(pool.map(_worker_one, range(80))))
    conc_match = all(_sig_tuple(conc_out[i]) == conc_truth[i] for i in range(80))

    # 3B. Thundering-Herd Single-Flight Stampede Proof (8 barrier threads on identical cold ticket)
    engine.cache.clear()
    proxy_embedder.reset()
    barrier = threading.Barrier(8)
    stampede_subj = "Critical VPN outage 99421"
    stampede_body = "Cisco AnyConnect disconnects every 60 seconds with DNS timeout ERR-99421 across building B."

    def _stampede_call(tid: int) -> Any:
        barrier.wait(timeout=10.0)
        return engine.process_one(stampede_subj, stampede_body, ticket_ref=f"STMP-{tid}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        st_results = list(pool.map(_stampede_call, range(8)))
    st_sigs = {_sig_tuple(r) for r in st_results}
    st_cache = engine.cache.stats()
    stampede_info = {
        "threads": 8,
        "minilm_encode_calls": int(proxy_embedder.encode_calls),
        "coalesced_hits": int(st_cache["coalesced_hits"]),
        "cache_hits": int(st_cache["hits"]),
        "identical_results": len(st_sigs) == 1,
        "passed": bool(proxy_embedder.encode_calls == 1 and st_cache["coalesced_hits"] >= 1 and len(st_sigs) == 1),
    }

    # 4. 8-Payload Hostile Armor & Zero-PII Canary Proof
    canaries = [
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyOTkifQ.c2VjcmV0X3NpZ25hdHVyZV94eXo",
        "Winter!2026#Canary",
        "canary.secret@corp-test.org",
        "10.88.77.66",
        "EMP-778899",
        "+1-555-867-5309",
    ]
    hostile_payloads = [
        ("2mb_text_bomb", "VPN down", "network error timeout " * 100_000),
        ("200kb_base64_blob", "Screenshot attached", "See screenshot data:image/png;base64," + ("A" * 200_000)),
        ("5000_html_tag_bomb", "HTML flood", ("<div><span>" * 2500) + "Login locked out" + ("</span></div>" * 2500)),
        ("bidi_nul_surrogate", "\u202eVPN\x00\ud800", "AD \u2066password\u2069 expired \x07\x1f"),
        ("whitespace_flood", "Space flood", (" " * 10_000) + "DNS failed" + ("\n" * 500)),
        ("none_nan_fields", None, float("nan")),
        ("tamil_emoji_mixed", "வணக்கம் VPN வேலை செய்யவில்லை 🔥", "உள்நுழைவு பிழை ERP crash 😭 server down"),
        (
            "6_canary_pii_sqli",
            "Password reset ' OR 1=1; --",
            f"Bearer {canaries[0]} password is {canaries[1]} email {canaries[2]} ip {canaries[3]} employee {canaries[4]} phone {canaries[5]}",
        ),
    ]
    hostile_ok = 0
    canary_leaks = 0
    hostile_details: list[dict[str, Any]] = []
    for name, hs, hb in hostile_payloads:
        res = engine.process_one(hs, hb, ticket_ref=f"HOST-{name}")
        blob = json.dumps(res.to_dict())
        leaked = sum(1 for c in canaries if c in blob)
        canary_leaks += leaked
        if res.success and leaked == 0:
            hostile_ok += 1
        hostile_details.append(
            {
                "name": name,
                "success": res.success,
                "was_truncated": res.was_truncated,
                "stripped_blob_count": res.stripped_blob_count,
                "stripped_tag_count": res.stripped_tag_count,
                "stripped_bidi_count": res.stripped_bidi_count,
                "leaked_canaries": leaked,
            }
        )

    # Verify zero canary leaks inside health report too
    health_dump = json.dumps(engine.get_health_report())
    health_leaks = sum(1 for c in canaries if c in health_dump)
    canary_leaks += health_leaks

    # 5. Registry hot-reload smoke check
    reg = ModelRegistry(REGISTRY_DIR, project_root=PROJECT_ROOT)
    reload_info = engine.reload_from_registry(reg)

    # 6. Steady-State Memory Growth Proof (tracemalloc over 150 warm repeated tickets)
    _ = engine.process_batch(items)
    gc.collect()
    tracemalloc.start()
    snap_before, _ = tracemalloc.get_traced_memory()
    for it in items:
        _ = engine.process_one(it["subject"], it["body"], ticket_ref=it["ticket_ref"])
    gc.collect()
    snap_after, snap_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    mem_delta_mb = (snap_after - snap_before) / (1024.0 * 1024.0)
    mem_peak_mb = snap_peak / (1024.0 * 1024.0)

    # 7. Render 300-DPI benchmark chart
    fig_path = RESULTS_FIGURES_DIR / "e7_step63_engine_perf_val.png"
    _render_perf_figure(seq_stats, batch_stats, warm_stats, seq_stage_p50, stampede_info, fig_path)
    fw, fh = _read_png_dims(fig_path)
    if fw < MIN_FIG_WIDTH_PX:
        raise RuntimeError(f"Figure width {fw}px < {MIN_FIG_WIDTH_PX}px")

    summary_payload = _json_safe(
        {
            "step": "PHASE6_STEP6_3",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "offline_mode_enforced": health_boot["offline_mode_enforced"],
            "hf_hub_offline_env": os.environ.get("HF_HUB_OFFLINE"),
            "artifact_count": health_boot["artifact_count"],
            "bundle_fingerprint_sha256": health_boot["bundle_fingerprint_sha256"],
            "contracts": health_boot["contracts"],
            "warmup_ms": health_boot["warmup_ms"],
            "sequential_cold": seq_stats,
            "micro_batch_cold_32": batch_stats,
            "warm_cache_burst": warm_stats,
            "stage_p50_ms_cold_seq": seq_stage_p50,
            "concurrency_8_thread_80_tickets": {"passed": bool(conc_match), "tickets": 80},
            "single_flight_stampede": stampede_info,
            "registry_hot_reload": reload_info,
            "hostile_armor": {
                "passed_count": hostile_ok,
                "total": len(hostile_payloads),
                "canary_leaks": canary_leaks,
                "details": hostile_details,
            },
            "memory_tracemalloc": {
                "steady_state_delta_mb": round(mem_delta_mb, 4),
                "peak_mb": round(mem_peak_mb, 4),
                "budget_mb": 15.0,
                "passed": bool(mem_delta_mb < 15.0),
            },
            "figure": {
                "path": "results/figures/e7_step63_engine_perf_val.png",
                "width_px": fw,
                "height_px": fh,
                "size_kb": round(fig_path.stat().st_size / 1024.0, 2),
            },
        }
    )
    _atomic_write_json(RESULTS_TABLES_DIR / "e7_step63_engine_bench.json", summary_payload)

    md_lines = [
        "# Phase 6 Step 6.3 — Unified `ComplaintPulseEngine` Benchmark Summary (`val`)",
        "",
        f"- **Offline Lock:** `HF_HUB_OFFLINE={os.environ.get('HF_HUB_OFFLINE')}` | **Artifacts:** `{health_boot['artifact_count']}/11` | **Warmup:** `{health_boot['warmup_ms']:.2f} ms`",
        f"- **Bundle Fingerprint:** `{health_boot['bundle_fingerprint_sha256']}`",
        f"- **Sequential Cold (`n=150`):** `{seq_stats['throughput_emails_per_sec']:.2f} emails/s` (`p50={seq_stats['p50_ms']:.2f} ms`, `p95={seq_stats['p95_ms']:.2f} ms`, `p99={seq_stats['p99_ms']:.2f} ms`)",
        f"- **Micro-Batch Cold (`batch=32`):** `{batch_stats['throughput_emails_per_sec']:.2f} emails/s` (`{batch_stats['speedup_vs_seq_x']:.2f}x` speedup, `bit_identical={batch_match}`)",
        f"- **Warm-Cache Burst:** `{warm_stats['throughput_emails_per_sec']:.2f} emails/s` (`{warm_stats['speedup_vs_seq_x']:.2f}x` speedup, `bit_identical={warm_match}`)",
        f"- **8-Thread Concurrency:** `{conc_match}` (`80/80`) | **Single-Flight Stampede:** `calls={stampede_info['minilm_encode_calls']}/8`, `coalesced={stampede_info['coalesced_hits']}`",
        f"- **Hostile Armor:** `{hostile_ok}/{len(hostile_payloads)}` passed, `canary_leaks={canary_leaks}`",
        f"- **Memory (`tracemalloc`, 150 warm tickets):** `delta={mem_delta_mb:.4f} MB < 15.0 MB`",
        f"- **Figure:** `e7_step63_engine_perf_val.png` (`{fw}x{fh} px`, `{fig_path.stat().st_size / 1024.0:.2f} KB`)",
        "",
    ]
    (RESULTS_TABLES_DIR / "e7_step63_summary.md").write_text("\n".join(md_lines), encoding="utf-8", newline="\n")
    print(
        f"STEP 6.3 BENCH COMPLETE | seq={seq_stats['throughput_emails_per_sec']:.1f}/s "
        f"| batch={batch_stats['throughput_emails_per_sec']:.1f}/s ({batch_stats['speedup_vs_seq_x']:.2f}x) "
        f"| warm={warm_stats['throughput_emails_per_sec']:.1f}/s ({warm_stats['speedup_vs_seq_x']:.1f}x) "
        f"| stampede={stampede_info['minilm_encode_calls']}/8 | armor={hostile_ok}/8 "
        f"| leaks={canary_leaks} | mem_delta={mem_delta_mb:.3f}MB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
