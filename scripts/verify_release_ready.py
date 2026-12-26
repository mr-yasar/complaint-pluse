"""14-Gate Fail-Closed Offline Release Auditor for Complaint Pulse v1.0.0.

Executes all 14 release-readiness gates strictly offline on CPU using Python
stdlib plus existing declared repository dependencies (zero PIL, zero network
calls, zero raw PII ever printed or persisted).

Outputs (when write_outputs=True):
  - results/tables/phase10_release_manifest.json
  - results/tables/phase10_release_summary.md

CLI usage:
  .venv/Scripts/python.exe scripts/verify_release_ready.py
  .venv/Scripts/python.exe scripts/verify_release_ready.py --skip-smoke --json
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import re
import stat
import struct
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.exp_e6_ops_intelligence import run_static_anti_cheat_scan
from scripts.check_leakage import run_leakage_audit

RELEASE_VERSION = "2.0.0"

MODEL_MANIFEST_REL = "results/models/PHASE1_TO_5_ARTIFACT_MANIFEST.json"
PHASE6_MANIFEST_REL = "results/models/PHASE6_HARDENING_MANIFEST.json"
V2_MANIFEST_REL = "results/models/v2/V2_ARTIFACT_MANIFEST.json"
LOCKED_MANIFEST_REL = "data/locked_test/MANIFEST.sha256"

VOLATILE_JSON_KEYS: frozenset[str] = frozenset(
    {
        "generated_at",
        "generated_at_utc",
        "timestamp",
        "timestamp_utc",
        "created_at",
        "created_at_utc",
        "elapsed_seconds",
        "duration_seconds",
        "wall_ms",
        "port",
        "git_dirty_entries",
        "git_clean",
    }
)

BUNDLE_CANONICAL_FILES: tuple[str, ...] = (
    "results/models/PHASE1_TO_5_ARTIFACT_MANIFEST.json",
    "results/models/PHASE6_HARDENING_MANIFEST.json",
    "results/models/v2/V2_ARTIFACT_MANIFEST.json",
    "data/locked_test/MANIFEST.sha256",
    "results/tables/phase7_pentest_report.json",
    "results/tables/e8_phase8_master_slo_verdict.json",
    "results/tables/e9_locked_test_final_report.json",
    "results/tables/e9_step92_iaa_report.json",
    "results/tables/e9_step93_baselines_slices_report.json",
    "results/tables/e9_phase9_master_lock.json",
    "results/tables/e11_v2_vs_v1_locked_test_report.json",
    "results/tables/e9_thesis_chapter4_tables.tex",
    "results/tables/e9_step92_iaa_table.tex",
    "results/tables/e9_step93_baselines_table.tex",
    "results/tables/e11_v2_vs_v1_locked_test_table.tex",
    "CHANGELOG.md",
    "README.md",
    "docs/PHASE10_CONTRACT.md",
    "docs/ARCHITECTURE_AND_SECURITY.md",
    "docs/THESIS_CHAPTER4_FINAL_RESULTS.md",
    "docs/VIVA_5MIN_DEMO_AND_QA.md",
)

BANNED_CDN_HOSTS: tuple[str, ...] = (
    "fonts.googleapis.com",
    "fonts.gstatic.com",
    "cdnjs.cloudflare.com",
    "unpkg.com",
    "cdn.jsdelivr.net",
    "jsdelivr.net",
    "ajax.googleapis.com",
)

BANNED_BADGE_CDN_URLS: tuple[str, ...] = (
    "img.shields.io",
    "fonts.googleapis.com",
    "fonts.gstatic.com",
    "cdnjs.cloudflare.com",
    "unpkg.com",
    "cdn.jsdelivr.net",
)

FORBIDDEN_FRONTEND_SRC_PATTERNS: tuple[str, ...] = (
    "dangerouslySetInnerHTML",
    "localStorage",
    "sessionStorage",
    "document.cookie",
    "eval(",
    "new Function(",
)

LATEX_CHAPTER4_FILES: tuple[str, ...] = (
    "results/tables/e9_thesis_chapter4_tables.tex",
    "results/tables/e9_step92_iaa_table.tex",
    "results/tables/e9_step93_baselines_table.tex",
    "results/tables/e11_v2_vs_v1_locked_test_table.tex",
)

REQUIRED_PARITY_TOKENS: tuple[str, ...] = (
    "100.00%",
    "99.74%",
    "81.78%",
    "81.83%",
    "89.78%",
    "88.99%",
    "94.63%",
    "95.38%",
    "34.61%",
    "29.95%",
    "0.3758",
    "53.88",
    "90.70%",
    "120",
    "322",
    "29/29",
    "28/28",
    "83.72%",
    "89.68%",
    "0.0016",
    "0.8776",
    "97.62%",
    "99.18%",
    "672/672",
    "977",
    "935",
    "42",
)

APPSEC_FUZZER_FIX_IDS: tuple[str, ...] = ("C08-03", "C11-02", "C12-05", "C10-08")

_PII_SPAN_RE = re.compile(
    r"[\w.+-]+@[\w-]+\.[\w.-]+"
    r"|\b(?:\d{1,3}\.){3}\d{1,3}\b"
    r"|\bEMP-\d{4,8}\b"
    r"|\b(?:\+?\d[\d\s-]{8,}\d)\b"
    r"|\bsk-[A-Za-z0-9]{12,}\b"
    r"|\bAKIA[A-Z0-9]{12,}\b"
    r"|\bghp_[A-Za-z0-9]{12,}\b"
)

_CREDENTIAL_REGEXES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ghp_token", re.compile(r"\b" + r"ghp" + r"_[A-Za-z0-9]{20,}")),
    ("github_pat_token", re.compile(r"\b" + r"github_pat" + r"_[A-Za-z0-9_]{20,}")),
    ("aiza_api_key", re.compile(r"\b" + r"AIza" + r"Sy[A-Za-z0-9_-]{30,}")),
    ("sk_proj_key", re.compile(r"\b" + r"sk-proj" + r"-[A-Za-z0-9_-]{20,}")),
    ("private_key_block", re.compile(r"-----" + r"BEGIN (?:RSA )?PRIVATE KEY-----")),
)

_PLACEHOLDER_TOKENS: tuple[str, ...] = (
    "TO" + "DO",
    "FIX" + "ME",
    "T" + "BD",
    "Coming " + "Soon",
)

_ABSOLUTE_PATH_RE = re.compile(
    r"(?i)"
    + r"(?:file:" + r"///"
    + r"|e:" + r"/complaint"
    + r"|e:" + r"\\complaint"
    + r"|c:" + r"\\users\\"
    + r"|/Users" + r"/)"
)

_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
_TRIPLE_FENCE_RE = re.compile(r"^\s*```", re.M)

_SKIP_DIRS: frozenset[str] = frozenset(
    {".venv", "node_modules", ".git", ".pytest_cache", "__pycache__", ".mypy_cache"}
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _strip_volatile_keys(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_volatile_keys(v)
            for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))
            if k not in VOLATILE_JSON_KEYS
        }
    if isinstance(obj, list):
        return [_strip_volatile_keys(item) for item in obj]
    return obj


def _canonical_file_sha256(path: Path) -> str:
    if path.suffix.lower() == ".json":
        parsed = json.loads(path.read_text(encoding="utf-8"))
        canonical = json.dumps(
            _strip_volatile_keys(parsed),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    normalized = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _read_png_ihdr(path: Path) -> tuple[bool, int, int]:
    with path.open("rb") as fh:
        header = fh.read(24)
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        return False, 0, 0
    width, height = struct.unpack(">II", header[16:24])
    return True, int(width), int(height)


def _load_pii_tokens_in_memory(pii_csv: Path) -> set[str]:
    """Load raw PII values strictly in memory for zero-leak scanning. Never print or persist."""
    tokens: set[str] = set()
    with pii_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            ent_raw = (row.get("pii_entities_json") or "").strip()
            if ent_raw.startswith("["):
                try:
                    for item in json.loads(ent_raw):
                        if isinstance(item, dict):
                            for key in ("value", "raw", "text", "span"):
                                val = str(item.get(key, "")).strip()
                                if len(val) >= 6:
                                    tokens.add(val)
                except ValueError:
                    continue
            blob = " ".join(
                (row.get(col) or "") for col in ("subject", "body", "sender_raw")
            )
            for match in _PII_SPAN_RE.findall(blob):
                tok = match.strip()
                if len(tok) >= 6:
                    tokens.add(tok)
    return tokens


def gate_1_model_manifests_intact(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Gate 1: Verify 11/11 v1 models, Phase 6 hardening manifest, and 4/4 v2.1 models."""
    m1_path = root / MODEL_MANIFEST_REL
    m6_path = root / PHASE6_MANIFEST_REL
    m2_path = root / V2_MANIFEST_REL
    errors: list[str] = []
    verified_p15 = 0
    expected_p15 = 0
    verified_p6_figs = 0
    verified_v2 = 0
    expected_v2 = 0

    if not m1_path.is_file():
        errors.append(f"MISSING:{MODEL_MANIFEST_REL}")
    else:
        m1 = json.loads(m1_path.read_text(encoding="utf-8"))
        artifacts = m1.get("artifacts", [])
        expected_p15 = len(artifacts)
        if expected_p15 != 11:
            errors.append(f"UNEXPECTED_ARTIFACT_COUNT:{expected_p15}")
        for entry in artifacts:
            rel = str(entry["path"])
            expected_sha = str(entry["sha256"]).lower()
            target = root / rel
            if not target.is_file():
                errors.append(f"MISSING:{rel}")
            elif _sha256_file(target).lower() != expected_sha:
                errors.append(f"SHA_MISMATCH:{rel}")
            else:
                verified_p15 += 1

    if not m6_path.is_file():
        errors.append(f"MISSING:{PHASE6_MANIFEST_REL}")
    else:
        m6 = json.loads(m6_path.read_text(encoding="utf-8"))
        if not bool(m6.get("registry_integrity_ok", False)):
            errors.append("PHASE6_REGISTRY_INTEGRITY_FALSE")
        if not bool(m6.get("step6_3_completed", False)):
            errors.append("PHASE6_STEP63_INCOMPLETE")
        if not bool(m6.get("step6_4_completed", False)):
            errors.append("PHASE6_STEP64_INCOMPLETE")
        for fig in m6.get("figures", []):
            fname = str(fig["filename"])
            expected_sha = str(fig["sha256"]).lower()
            fpath = root / "results" / "figures" / fname
            if not fpath.is_file():
                errors.append(f"MISSING_FIG:{fname}")
            elif _sha256_file(fpath).lower() != expected_sha:
                errors.append(f"SHA_MISMATCH_FIG:{fname}")
            else:
                verified_p6_figs += 1

    if not m2_path.is_file():
        errors.append(f"MISSING:{V2_MANIFEST_REL}")
    else:
        m2 = json.loads(m2_path.read_text(encoding="utf-8"))
        v2_artifacts = m2.get("artifacts", [])
        expected_v2 = len(v2_artifacts)
        if expected_v2 != 4:
            errors.append(f"UNEXPECTED_V2_ARTIFACT_COUNT:{expected_v2}")
        for entry in v2_artifacts:
            rel = str(entry["path"])
            expected_sha = str(entry["sha256"]).lower()
            target = root / rel
            if not target.is_file():
                errors.append(f"MISSING_V2:{rel}")
            elif _sha256_file(target).lower() != expected_sha:
                errors.append(f"SHA_MISMATCH_V2:{rel}")
            else:
                verified_v2 += 1

    return {
        "gate": "model_manifests_intact",
        "passed": len(errors) == 0,
        "phase1_to_5_verified": verified_p15,
        "phase1_to_5_expected": expected_p15,
        "phase6_figures_verified": verified_p6_figs,
        "v2_verified": verified_v2,
        "v2_expected": expected_v2,
        "errors": errors,
    }


def gate_2_locked_test_and_leakage_6_of_6(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Gate 2: Verify 3/3 locked-test SHA-256 digests, 0o444 modes, and 6/6 anti-leakage."""
    manifest_path = root / LOCKED_MANIFEST_REL
    locked_dir = manifest_path.parent
    errors: list[str] = []
    verified_files: list[str] = []

    if not manifest_path.is_file():
        errors.append(f"MISSING:{LOCKED_MANIFEST_REL}")
    else:
        manifest_mode = stat.S_IMODE(manifest_path.stat().st_mode)
        if manifest_mode != 0o444:
            errors.append(f"MODE_NOT_0444:MANIFEST.sha256:{oct(manifest_mode)}")
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if len(parts) < 2:
                errors.append("MALFORMED_MANIFEST_LINE")
                continue
            expected_sha, fname = parts[0].lower(), parts[-1]
            target = locked_dir / fname
            if not target.is_file():
                errors.append(f"MISSING:{fname}")
                continue
            mode = stat.S_IMODE(target.stat().st_mode)
            if mode != 0o444:
                errors.append(f"MODE_NOT_0444:{fname}:{oct(mode)}")
            if _sha256_file(target).lower() != expected_sha:
                errors.append(f"SHA_MISMATCH:{fname}")
            else:
                verified_files.append(fname)

    leakage_status = "SKIPPED"
    leakage_passed = False
    if len(errors) == 0:
        proc = subprocess.run(
            [sys.executable, str(root / "scripts" / "check_leakage.py")],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            try:
                parsed = json.loads(proc.stdout)
                leakage_status = str(parsed.get("status", "UNKNOWN"))
                checks = parsed.get("checks", {})
                leakage_passed = (
                    leakage_status == "PASS"
                    and len(checks) == 6
                    and all(bool(v.get("passed", False)) for v in checks.values())
                )
            except ValueError:
                errors.append("LEAKAGE_JSON_PARSE_ERROR")
        else:
            errors.append(f"LEAKAGE_EXIT_{proc.returncode}")
            # Fallback check only in case check_leakage ran directly
            leak_res = run_leakage_audit(
                splits_dir=root / "data" / "splits",
                pii_eval_dir=root / "data" / "pii_eval",
                locked_dir=locked_dir,
                out_report=root / "results" / "tables" / "leakage_audit_report.json",
            )
            leakage_status = str(leak_res.get("status", "FAIL"))

    if not leakage_passed and len(errors) == 0:
        errors.append(f"LEAKAGE_NOT_PASS:{leakage_status}")

    return {
        "gate": "locked_test_and_leakage_6_of_6",
        "passed": len(errors) == 0 and leakage_passed and len(verified_files) == 3,
        "locked_verified_count": len(verified_files),
        "locked_files": sorted(verified_files),
        "leakage_status": leakage_status,
        "errors": errors,
    }


def gate_3_phase7_8_9_master_seals_green(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Gate 3: Verify Phase 7 pentest, Phase 8 SRE/Chaos/Fuzzer, and Phase 9 Master Lock."""
    errors: list[str] = []
    p7_path = root / "results" / "tables" / "phase7_pentest_report.json"
    p8_path = root / "results" / "tables" / "e8_phase8_master_slo_verdict.json"
    p9_path = root / "results" / "tables" / "e9_phase9_master_lock.json"

    for p in (p7_path, p8_path, p9_path):
        if not p.is_file():
            errors.append(f"MISSING:{p.relative_to(root).as_posix()}")

    if errors:
        return {"gate": "phase7_8_9_master_seals_green", "passed": False, "errors": errors}

    p7 = json.loads(p7_path.read_text(encoding="utf-8"))
    p8 = json.loads(p8_path.read_text(encoding="utf-8"))
    p9 = json.loads(p9_path.read_text(encoding="utf-8"))

    if p7.get("status") != "PASS":
        errors.append(f"P7_STATUS:{p7.get('status')}")
    if int(p7.get("canary_pii_leaks", -1)) != 0:
        errors.append("P7_CANARY_PII_LEAK")
    if int(p7.get("traceback_leaks", -1)) != 0:
        errors.append("P7_TRACEBACK_LEAK")
    if int(p7.get("static_ast_scan", {}).get("violation_count", -1)) != 0:
        errors.append("P7_AST_VIOLATIONS")
    if not bool(p8.get("phase8_all_gates_passed", False)):
        errors.append("P8_NOT_ALL_PASSED")
    if not bool(p9.get("phase9_all_gates_passed", False)):
        errors.append("P9_NOT_ALL_PASSED")
    for step_key in ("step91", "step92", "step93"):
        if step_key not in p9:
            errors.append(f"P9_MISSING_{step_key}")
    if not bool(p9.get("step93", {}).get("all_step93_passed", False)):
        errors.append("P9_STEP93_FAILED")

    return {
        "gate": "phase7_8_9_master_seals_green",
        "passed": len(errors) == 0,
        "phase7_status": str(p7.get("status")),
        "phase8_all_gates_passed": bool(p8.get("phase8_all_gates_passed", False)),
        "phase9_all_gates_passed": bool(p9.get("phase9_all_gates_passed", False)),
        "errors": errors,
    }


def gate_4_all_figures_valid_high_res_png(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Gate 4: Verify every results/figures/*.png via stdlib PNG IHDR (width >= 1500 px)."""
    fig_dir = root / "results" / "figures"
    errors: list[str] = []
    inventory: list[dict[str, Any]] = []
    if not fig_dir.is_dir():
        return {
            "gate": "all_figures_valid_high_res_png",
            "passed": False,
            "figure_count": 0,
            "errors": ["MISSING:results/figures"],
            "figures": [],
        }
    pngs = sorted(fig_dir.glob("*.png"))
    if not pngs:
        errors.append("NO_PNG_FIGURES_FOUND")
    for path in pngs:
        size_bytes = path.stat().st_size
        valid_sig, width, height = _read_png_ihdr(path)
        if size_bytes == 0:
            errors.append(f"EMPTY:{path.name}")
        elif not valid_sig:
            errors.append(f"INVALID_PNG_IHDR:{path.name}")
        elif width < 1500:
            errors.append(f"LOW_RES:{path.name}:{width}px")
        inventory.append(
            {
                "filename": path.name,
                "width": width,
                "height": height,
                "size_kb": round(size_bytes / 1024.0, 2),
            }
        )
    return {
        "gate": "all_figures_valid_high_res_png",
        "passed": len(errors) == 0 and len(inventory) >= 31,
        "figure_count": len(inventory),
        "errors": errors if len(inventory) >= 31 else errors + [f"INSUFFICIENT_FIGURES:{len(inventory)}<31"],
        "figures": inventory,
    }


def gate_5_frontend_offline_zero_cdn_and_hygiene(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Gate 5: Verify built SPA dist has 0 CDN URLs and frontend/src has 0 XSS/storage anti-patterns."""
    dist_dir = root / "frontend" / "dist"
    assets_dir = dist_dir / "assets"
    src_dir = root / "frontend" / "src"
    errors: list[str] = []
    cdn_hits: list[str] = []
    src_hits: list[str] = []
    asset_count = 0
    gzip_kb = 0.0

    index_path = dist_dir / "index.html"
    if not index_path.is_file():
        errors.append("MISSING:frontend/dist/index.html")
    else:
        html_txt = index_path.read_text(encoding="utf-8", errors="ignore")
        for host in BANNED_CDN_HOSTS:
            if host in html_txt.lower():
                cdn_hits.append(f"index.html:{host}")

    if not assets_dir.is_dir():
        errors.append("MISSING:frontend/dist/assets")
    else:
        import gzip

        for asset in sorted(p for p in assets_dir.iterdir() if p.is_file()):
            asset_count += 1
            if asset.suffix.lower() in {".js", ".css", ".html"}:
                raw = asset.read_bytes()
                gzip_kb += len(gzip.compress(raw)) / 1024.0
                txt = raw.decode("utf-8", errors="ignore").lower()
                for host in BANNED_CDN_HOSTS:
                    if host in txt:
                        cdn_hits.append(f"{asset.name}:{host}")
        if asset_count == 0:
            errors.append("EMPTY:frontend/dist/assets")

    if not src_dir.is_dir():
        errors.append("MISSING:frontend/src")
    else:
        for src_file in sorted(src_dir.rglob("*")):
            if not src_file.is_file() or src_file.suffix.lower() not in {".ts", ".tsx", ".js", ".jsx"}:
                continue
            if "__tests__" in src_file.parts:
                continue
            txt = src_file.read_text(encoding="utf-8", errors="ignore")
            for pat in FORBIDDEN_FRONTEND_SRC_PATTERNS:
                if pat in txt:
                    rel = src_file.relative_to(root).as_posix()
                    src_hits.append(f"{rel}:{pat}")

    if cdn_hits:
        errors.append(f"CDN_HITS:{len(cdn_hits)}")
    if src_hits:
        errors.append(f"SRC_HYGIENE_HITS:{len(src_hits)}")

    return {
        "gate": "frontend_offline_zero_cdn_and_hygiene",
        "passed": len(errors) == 0,
        "asset_count": asset_count,
        "assets_gzip_kb": round(gzip_kb, 2),
        "cdn_hits": cdn_hits,
        "src_hygiene_hits": src_hits,
        "errors": errors,
    }


def _iter_release_markdown_docs(root: Path) -> list[Path]:
    docs: list[Path] = []
    for rel in ("README.md", "CHANGELOG.md"):
        p = root / rel
        if p.is_file():
            docs.append(p)
    docs_dir = root / "docs"
    if docs_dir.is_dir():
        docs.extend(sorted(docs_dir.glob("*.md")))
    return docs


_DIST_BANNED_PASSWORD_TOKENS: tuple[str, ...] = (
    "Nexora" + "!Access2026",
    "Nexora" + "!Net2026",
    "Nexora" + "!Network2026",
    "Nexora" + "!App2026",
    "Nexora" + "!Admin2026",
    "Nexora" + "!",
)


def _exists_case_sensitive(root: Path, target: Path) -> bool:
    """Walk every path segment via os.listdir() so NTFS case mismatches fail closed."""
    root_resolved = root.resolve()
    norm_path = Path(os.path.normpath(str(target)))
    try:
        rel = norm_path.relative_to(root_resolved)
    except ValueError:
        return norm_path.exists()
    cur = root_resolved
    for part in rel.parts:
        if not cur.is_dir():
            return False
        if part not in os.listdir(cur):
            return False
        cur = cur / part
    return cur.exists()


def gate_6_zero_broken_links_and_balanced_fences(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Gate 6: Verify 0 broken/case-mismatched relative Markdown links, balanced fences, and 0 CDN URLs."""
    docs = _iter_release_markdown_docs(root)
    errors: list[str] = []
    broken_links: list[str] = []
    unbalanced_fences: list[str] = []
    cdn_urls: list[str] = []

    if not docs:
        errors.append("NO_MARKDOWN_DOCS_FOUND")

    phase10_strict = {
        "README.md",
        "CHANGELOG.md",
        "docs/PHASE10_CONTRACT.md",
        "docs/ARCHITECTURE_AND_SECURITY.md",
        "docs/THESIS_CHAPTER4_FINAL_RESULTS.md",
        "docs/VIVA_5MIN_DEMO_AND_QA.md",
    }

    for doc in docs:
        rel = doc.relative_to(root).as_posix()
        txt = doc.read_text(encoding="utf-8")
        fence_count = len(_TRIPLE_FENCE_RE.findall(txt))
        if fence_count % 2 != 0:
            unbalanced_fences.append(f"{rel}:{fence_count}")

        lower = txt.lower()
        for host in BANNED_BADGE_CDN_URLS:
            if rel in phase10_strict:
                if host in lower:
                    cdn_urls.append(f"{rel}:{host}")
            else:
                if f"https://{host}" in lower or f"http://{host}" in lower or f"//{host}" in lower:
                    cdn_urls.append(f"{rel}:{host}")

        for match in _LINK_RE.finditer(txt):
            raw = match.group(1).strip()
            if raw.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target_str = raw.split("#", 1)[0].split("?", 1)[0]
            if not target_str:
                continue
            joined = Path(os.path.normpath(str(doc.parent / target_str)))
            if not _exists_case_sensitive(root, joined):
                broken_links.append(f"{rel}->{raw}")

    if broken_links:
        errors.append(f"BROKEN_LINKS:{len(broken_links)}")
    if unbalanced_fences:
        errors.append(f"UNBALANCED_FENCES:{len(unbalanced_fences)}")
    if cdn_urls:
        errors.append(f"CDN_URLS:{len(cdn_urls)}")

    return {
        "gate": "zero_broken_links_and_balanced_fences",
        "passed": len(errors) == 0,
        "docs_checked": len(docs),
        "broken_links": broken_links,
        "unbalanced_fences": unbalanced_fences,
        "cdn_urls": cdn_urls,
        "errors": errors,
    }


def gate_7_cross_doc_json_parity_and_structure(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Gate 7: Cross-check sealed JSON metrics verbatim across README/Ch4/Viva + required structure + 4 LaTeX."""
    errors: list[str] = []
    required_docs = {
        "readme": root / "README.md",
        "ch4": root / "docs" / "THESIS_CHAPTER4_FINAL_RESULTS.md",
        "viva": root / "docs" / "VIVA_5MIN_DEMO_AND_QA.md",
    }
    texts: dict[str, str] = {}
    for key, path in required_docs.items():
        if not path.is_file():
            errors.append(f"MISSING:{path.relative_to(root).as_posix()}")
        else:
            texts[key] = path.read_text(encoding="utf-8")

    if len(texts) == 3:
        combined = "\n".join(texts.values())
        missing_tokens = [tok for tok in REQUIRED_PARITY_TOKENS if tok not in combined]
        if missing_tokens:
            errors.append(f"MISSING_PARITY_TOKENS:{missing_tokens}")

        # Verify numeric values directly against sealed source JSONs (v1 + v2.1)
        e9 = json.loads((root / "results" / "tables" / "e9_locked_test_final_report.json").read_text(encoding="utf-8"))
        e93 = json.loads((root / "results" / "tables" / "e9_step93_baselines_slices_report.json").read_text(encoding="utf-8"))
        e8 = json.loads((root / "results" / "tables" / "e8_phase8_master_slo_verdict.json").read_text(encoding="utf-8"))
        p7 = json.loads((root / "results" / "tables" / "phase7_pentest_report.json").read_text(encoding="utf-8"))
        e11 = json.loads((root / "results" / "tables" / "e11_v2_vs_v1_locked_test_report.json").read_text(encoding="utf-8"))

        e11_bal = e11["splits"]["test_balanced"]["routing"]
        e11_skw = e11["splits"]["test_skewed"]["routing"]
        e11_sop = e11["sop_rag_totals_450"]

        json_checks = [
            f"{e9['benchmarks']['pii_final_100']['micro_recall']['point'] * 100:.2f}%",
            f"{e9['benchmarks']['pii_final_100']['micro_f1']['point'] * 100:.2f}%",
            f"{e9['benchmarks']['test_balanced']['routing_3way_ablation']['Full_CRS']['accuracy']['point'] * 100:.2f}%",
            f"{e9['benchmarks']['test_balanced']['routing_3way_ablation']['Full_CRS']['macro_f1']['point'] * 100:.2f}%",
            f"{e9['benchmarks']['test_skewed']['routing_3way_ablation']['Full_CRS']['accuracy']['point'] * 100:.2f}%",
            f"{e9['benchmarks']['test_skewed']['routing_3way_ablation']['Full_CRS']['macro_f1']['point'] * 100:.2f}%",
            f"{e93['footprint_and_tco']['frozen_artifacts_disk_mb']:.4f}",
            str(e8["step83"]["probes_passed"]),
            f"{p7['owasp_findings']['route_auth_sweep']['checked_unauth_401']}/{p7['owasp_findings']['route_auth_sweep']['checked_unauth_401']}",
            f"{p7['owasp_findings']['contract_sync']['frontend_paths_checked']}/{p7['owasp_findings']['contract_sync']['frontend_paths_checked']}",
            f"{e11_bal['v2_1_Full_CRS']['macro_f1']['point'] * 100:.2f}%",
            f"{e11_skw['v2_1_Full_CRS']['macro_f1']['point'] * 100:.2f}%",
            f"{e11_bal['paired_contrasts']['v2_1_vs_b4_svc']['mcnemar_p_holm']:.4f}",
            f"{e11_bal['known_vs_unseen_slices']['zero_day_ood_auroc']:.4f}",
            f"{e11_bal['known_vs_unseen_slices']['total_unseen_catch_rate'] * 100:.2f}%",
            f"{e11_skw['v2_1_Full_CRS']['auto_routed_accuracy'] * 100:.2f}%",
            f"{e11_sop['total_valid_citations']}/{e11_sop['total_citations']}",
        ]
        missing_live = [tok for tok in json_checks if tok not in combined]
        if missing_live:
            errors.append(f"LIVE_JSON_PARITY_MISS:{missing_live}")

        ch4 = texts["ch4"]
        missing_rqs = [f"RQ{i}" for i in range(1, 6) if f"RQ{i}" not in ch4]
        missing_secs = [f"4.{i}" for i in range(1, 12) if not re.search(rf"\b4\.{i}\b", ch4)]
        if missing_rqs:
            errors.append(f"CH4_MISSING_RQS:{missing_rqs}")
        if missing_secs:
            errors.append(f"CH4_MISSING_SECS:{missing_secs}")
        if "Threats to Validity" not in ch4:
            errors.append("CH4_MISSING_THREATS_TO_VALIDITY")

        viva = texts["viva"]
        missing_qs = [f"Q{i}" for i in range(1, 36) if not re.search(rf"\bQ{i}\b", viva)]
        if missing_qs:
            errors.append(f"VIVA_MISSING_QS:{missing_qs}")
        if not ("0:00" in viva and "5:00" in viva):
            errors.append("VIVA_MISSING_5MIN_BEATS")
        if not ("10-Slide" in viva or "Slide 10" in viva):
            errors.append("VIVA_MISSING_10SLIDE_PPT")

    missing_tex = [rel for rel in LATEX_CHAPTER4_FILES if not (root / rel).is_file()]
    if missing_tex:
        errors.append(f"MISSING_TEX:{missing_tex}")

    # Cross-doc test-count sync guard (fail closed on stale v1 headline counts in current-version docs)
    expected_total_triple = ("977", "935", "42")
    stale_doc_counts: list[str] = []
    sync_docs = (
        "README.md",
        "CHANGELOG.md",
        "docs/PHASE10_CONTRACT.md",
        "docs/THESIS_CHAPTER4_FINAL_RESULTS.md",
        "docs/VIVA_5MIN_DEMO_AND_QA.md",
    )
    for rel in sync_docs:
        dp = root / rel
        if not dp.is_file():
            continue
        dtxt = dp.read_text(encoding="utf-8")
        # Scope stale-count checks to the active v2.0.0 release section for historical-log docs
        # so authentic v1.0.0 archive entries remain preserved verbatim.
        if rel == "CHANGELOG.md" and "## [1.0.0]" in dtxt:
            active_txt = dtxt.split("## [1.0.0]", 1)[0]
        elif rel == "docs/PHASE10_CONTRACT.md" and "## Phase 11" in dtxt:
            active_txt = dtxt.split("## Phase 11", 1)[1]
        else:
            active_txt = dtxt
        for req_num in expected_total_triple:
            if req_num not in active_txt:
                stale_doc_counts.append(f"{rel}:missing_{req_num}")
        for stale in ("891", "855", "875", "847", "811"):
            if re.search(rf"\b{stale}\b", active_txt):
                stale_doc_counts.append(f"{rel}:stale_{stale}")
    if stale_doc_counts:
        errors.append(f"STALE_TEST_COUNTS:{stale_doc_counts}")

    return {
        "gate": "cross_doc_json_parity_and_structure",
        "passed": len(errors) == 0,
        "parity_tokens_checked": len(REQUIRED_PARITY_TOKENS),
        "latex_tables_present": len(LATEX_CHAPTER4_FILES) - len(missing_tex),
        "latex_tables_expected": len(LATEX_CHAPTER4_FILES),
        "errors": errors,
    }


def gate_8_zero_raw_pii_across_all_docs_and_tables(
    root: Path = PROJECT_ROOT,
    pii_csv: Path | None = None,
) -> dict[str, Any]:
    """Gate 8: Scan all docs and results/tables against raw PII from pii_final_100.csv (in memory only)."""
    target_pii_csv = pii_csv if pii_csv is not None else (root / "data" / "locked_test" / "pii_final_100.csv")
    if not target_pii_csv.is_file():
        return {
            "gate": "zero_raw_pii_across_all_docs_and_tables",
            "passed": False,
            "raw_tokens_scanned": 0,
            "match_count": 0,
            "matched_files": [],
            "errors": ["MISSING:pii_final_100.csv"],
        }

    raw_tokens = _load_pii_tokens_in_memory(target_pii_csv)
    scan_files = list(_iter_release_markdown_docs(root))
    tables_dir = root / "results" / "tables"
    if tables_dir.is_dir():
        for ext in ("*.json", "*.md", "*.csv", "*.tex"):
            scan_files.extend(sorted(tables_dir.glob(ext)))

    match_count = 0
    matched_files: list[str] = []
    for path in scan_files:
        txt = path.read_text(encoding="utf-8", errors="ignore")
        file_hits = sum(1 for tok in raw_tokens if tok in txt)
        if file_hits > 0:
            match_count += file_hits
            matched_files.append(path.relative_to(root).as_posix())

    return {
        "gate": "zero_raw_pii_across_all_docs_and_tables",
        "passed": match_count == 0 and len(raw_tokens) > 0,
        "raw_tokens_scanned": len(raw_tokens),
        "files_scanned": len(scan_files),
        "match_count": match_count,
        "matched_files": matched_files,
        "errors": [] if match_count == 0 else [f"RAW_PII_MATCHES:{match_count}"],
    }


def gate_9_machine_portability_zero_absolute_paths(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Gate 9: Verify zero hardcoded local machine paths across docs and LaTeX tables."""
    scan_files = list(_iter_release_markdown_docs(root))
    tables_dir = root / "results" / "tables"
    if tables_dir.is_dir():
        scan_files.extend(sorted(tables_dir.glob("*.tex")))

    hits: list[str] = []
    for path in scan_files:
        txt = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(txt.splitlines(), start=1):
            if _ABSOLUTE_PATH_RE.search(line):
                rel = path.relative_to(root).as_posix()
                hits.append(f"{rel}:{lineno}")

    return {
        "gate": "machine_portability_zero_absolute_paths",
        "passed": len(hits) == 0,
        "files_scanned": len(scan_files),
        "hit_count": len(hits),
        "hits": hits,
        "errors": [] if not hits else [f"ABSOLUTE_PATH_HITS:{len(hits)}"],
    }


def gate_10_secret_scan_large_file_and_repo_hygiene(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Gate 10: Check placeholders, stray files, credential patterns, and unexpected >10MB files."""
    errors: list[str] = []

    # 1. Placeholders in README, CHANGELOG, and Phase 10 docs
    placeholder_docs = [
        root / "README.md",
        root / "CHANGELOG.md",
        root / "docs" / "PHASE10_CONTRACT.md",
        root / "docs" / "ARCHITECTURE_AND_SECURITY.md",
        root / "docs" / "THESIS_CHAPTER4_FINAL_RESULTS.md",
        root / "docs" / "VIVA_5MIN_DEMO_AND_QA.md",
    ]
    placeholder_hits: list[str] = []
    for doc in placeholder_docs:
        if not doc.is_file():
            continue
        txt = doc.read_text(encoding="utf-8")
        for tok in _PLACEHOLDER_TOKENS:
            if re.search(rf"\b{re.escape(tok)}\b", txt, re.I):
                placeholder_hits.append(f"{doc.relative_to(root).as_posix()}:{tok}")

    # 2. Stray files and unexpected >10MB files
    stray_files: list[str] = []
    large_files: list[str] = []
    allowed_dbs = {"data/complaint_pulse.db"}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(part in _SKIP_DIRS for part in rel_parts):
            continue
        rel = path.relative_to(root).as_posix()
        in_sandbox = len(rel_parts) >= 2 and rel_parts[0] == "results" and rel_parts[1] == "sandbox"
        if (
            not in_sandbox
            and rel not in allowed_dbs
            and (path.suffix.lower() in {".db", ".db-wal", ".db-shm", ".jsonl", ".tmp"} or path.name == ".env")
        ):
            stray_files.append(rel)
        excluded_large = (
            (len(rel_parts) >= 2 and rel_parts[0] == "results" and rel_parts[1] == "models")
            or (len(rel_parts) >= 2 and rel_parts[0] == "data" and rel_parts[1] == "raw")
        )
        if not excluded_large and path.stat().st_size > 10 * 1024 * 1024:
            large_files.append(f"{rel}:{round(path.stat().st_size / (1024 * 1024), 2)}MB")

    # 3. Credential patterns across docs, code, and frontend/src
    cred_hits: list[str] = []
    cred_targets: list[Path] = []
    for name in ("README.md", "CHANGELOG.md"):
        p = root / name
        if p.is_file():
            cred_targets.append(p)
    for subdir in ("docs", "scripts", "api", "core"):
        d = root / subdir
        if d.is_dir():
            for p in sorted(d.rglob("*")):
                if p.is_file() and p.suffix.lower() in {".md", ".py"} and "__pycache__" not in p.parts:
                    cred_targets.append(p)
    fe_src = root / "frontend" / "src"
    if fe_src.is_dir():
        for p in sorted(fe_src.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".ts", ".tsx", ".js", ".jsx"}:
                cred_targets.append(p)
    for path in cred_targets:
        txt = path.read_text(encoding="utf-8", errors="ignore")
        for label, pat in _CREDENTIAL_REGEXES:
            if pat.search(txt):
                cred_hits.append(f"{path.relative_to(root).as_posix()}:{label}")

    # 4. Scan frontend/dist/ for baked plaintext dev passwords
    dist_pw_hits: list[str] = []
    dist_dir = root / "frontend" / "dist"
    if dist_dir.is_dir():
        for dp in sorted(dist_dir.rglob("*")):
            if not dp.is_file() or dp.suffix.lower() not in {".html", ".js", ".mjs", ".css"}:
                continue
            dtxt = dp.read_text(encoding="utf-8", errors="ignore")
            for tok in _DIST_BANNED_PASSWORD_TOKENS:
                if tok in dtxt:
                    dist_pw_hits.append(f"{dp.relative_to(root).as_posix()}:{tok}")
                    break

    if placeholder_hits:
        errors.append(f"PLACEHOLDER_HITS:{len(placeholder_hits)}")
    if stray_files:
        errors.append(f"STRAY_FILES:{stray_files}")
    if cred_hits:
        errors.append(f"CREDENTIAL_HITS:{len(cred_hits)}")
    if dist_pw_hits:
        errors.append(f"DIST_PASSWORD_HITS:{dist_pw_hits}")
    if large_files:
        errors.append(f"LARGE_FILES:{large_files}")

    return {
        "gate": "secret_scan_large_file_and_repo_hygiene",
        "passed": len(errors) == 0,
        "placeholder_hits": placeholder_hits,
        "stray_files": stray_files,
        "credential_hits": cred_hits,
        "dist_password_hits": dist_pw_hits,
        "large_files": large_files,
        "errors": errors,
    }


def gate_11_launcher_offline_preflight_and_hardened_smoke(
    root: Path = PROJECT_ROOT,
    *,
    skip_smoke: bool = False,
) -> dict[str, Any]:
    """Gate 11: Run launcher --check-only --engine v2 and (unless --skip-smoke) dual-engine hardened smoke tests."""
    errors: list[str] = []
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    launcher = str(root / "scripts" / "run_complaint_pulse.py")

    chk = subprocess.run(
        [sys.executable, launcher, "--check-only", "--engine", "v2"],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    preflight_ok = chk.returncode == 0 and "PREFLIGHT_OK" in chk.stdout
    if not preflight_ok:
        errors.append(f"PREFLIGHT_FAILED:rc={chk.returncode}")

    smoke_v1_ok: bool | None = None
    smoke_v2_ok: bool | None = None
    if not skip_smoke:
        smk1 = subprocess.run(
            [sys.executable, launcher, "--smoke-test", "--hardened", "--engine", "v1"],
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        smoke_v1_ok = smk1.returncode == 0 and "SMOKE_TEST_PASSED" in smk1.stdout
        if not smoke_v1_ok:
            errors.append(f"SMOKE_V1_FAILED:rc={smk1.returncode}")

        smk2 = subprocess.run(
            [sys.executable, launcher, "--smoke-test", "--hardened", "--engine", "v2"],
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        smoke_v2_ok = smk2.returncode == 0 and "SMOKE_TEST_PASSED" in smk2.stdout
        if not smoke_v2_ok:
            errors.append(f"SMOKE_V2_FAILED:rc={smk2.returncode}")

    smoke_ok = None if skip_smoke else (bool(smoke_v1_ok) and bool(smoke_v2_ok))
    return {
        "gate": "launcher_offline_preflight_and_hardened_smoke",
        "passed": preflight_ok and (skip_smoke or bool(smoke_ok)),
        "preflight_ok": preflight_ok,
        "smoke_skipped": skip_smoke,
        "smoke_v1_ok": smoke_v1_ok,
        "smoke_v2_ok": smoke_v2_ok,
        "smoke_ok": smoke_ok,
        "errors": errors,
    }


def gate_12_static_ast_and_requirements_coverage_clean(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Gate 12: Repo-wide static AST anti-cheat scan (0 violations) and 100% requirements.txt coverage."""
    errors: list[str] = []
    ast_res = run_static_anti_cheat_scan(root)
    violation_count = sum(int(v) for v in ast_res.get("counts", {}).values())
    if not bool(ast_res.get("passed", False)) or violation_count != 0:
        errors.append(f"AST_VIOLATIONS:{violation_count}")

    req_path = root / "requirements.txt"
    missing_deps: list[str] = []
    pil_hits: list[str] = []
    if not req_path.is_file():
        errors.append("MISSING:requirements.txt")
    else:
        req_lines = req_path.read_text(encoding="utf-8").splitlines()
        declared = {
            re.split(r"[<>=!~\[]", ln.strip())[0].lower().replace("_", "-")
            for ln in req_lines
            if ln.strip() and not ln.strip().startswith("#")
        }
        import_map = {
            "dotenv": "python-dotenv",
            "sklearn": "scikit-learn",
            "sentence_transformers": "sentence-transformers",
            # pydantic is a direct transitive dependency of declared fastapi
            "pydantic": "fastapi",
        }
        stdlib = getattr(sys, "stdlib_module_names", set())
        local_pkgs = {"core", "config", "scripts", "experiments", "api"}
        for subdir in ("core", "config", "api", "experiments", "scripts"):
            base = root / subdir
            if not base.is_dir():
                continue
            for py_file in sorted(base.rglob("*.py")):
                if "__pycache__" in py_file.parts:
                    continue
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=py_file.name)
                for node in ast.walk(tree):
                    tops: list[str] = []
                    if isinstance(node, ast.Import):
                        tops.extend(a.name.split(".")[0] for a in node.names)
                    elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                        tops.append(node.module.split(".")[0])
                    for top in tops:
                        if top == "PIL":
                            pil_hits.append(py_file.relative_to(root).as_posix())
                            continue
                        if top in stdlib or top in local_pkgs:
                            continue
                        pkg = import_map.get(top, top).lower().replace("_", "-")
                        if pkg not in declared:
                            missing_deps.append(f"{py_file.relative_to(root).as_posix()}:{top}")

    if pil_hits:
        errors.append(f"BANNED_PIL_IMPORTS:{pil_hits}")
    if missing_deps:
        errors.append(f"UNDECLARED_DEPS:{missing_deps}")

    return {
        "gate": "static_ast_and_requirements_coverage_clean",
        "passed": len(errors) == 0,
        "files_scanned": int(ast_res.get("files_scanned", 0)),
        "ast_violation_count": violation_count,
        "undeclared_deps": missing_deps,
        "pil_imports": pil_hits,
        "errors": errors,
    }


def gate_13_changelog_v1_0_0_present_and_consistent(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Gate 13: Verify CHANGELOG.md Keep-a-Changelog [2.0.0] and [1.0.0], 4 AppSec fixes, and sealed KPIs."""
    cl_path = root / "CHANGELOG.md"
    errors: list[str] = []
    if not cl_path.is_file():
        return {
            "gate": "changelog_v1_0_0_present_and_consistent",
            "passed": False,
            "errors": ["MISSING:CHANGELOG.md"],
        }
    txt = cl_path.read_text(encoding="utf-8")
    if "## [2.0.0]" not in txt:
        errors.append("MISSING_V2_0_0_HEADER")
    if "## [1.0.0]" not in txt:
        errors.append("MISSING_V1_0_0_HEADER")
    for section in ("### Added", "### Security"):
        if section not in txt:
            errors.append(f"MISSING_SECTION:{section}")
    missing_fixes = [fid for fid in APPSEC_FUZZER_FIX_IDS if fid not in txt]
    if missing_fixes:
        errors.append(f"MISSING_APPSEC_FIXES:{missing_fixes}")
    required_cl_tokens = (
        "100.00%",
        "99.74%",
        "81.78%",
        "89.78%",
        "94.63%",
        "95.38%",
        "34.61%",
        "29.95%",
        "0.3758",
        "6.3267",
        "83.72%",
        "89.68%",
        "97.62%",
        "672/672",
        "977",
        "935",
        "42",
    )
    missing_kpis = [tok for tok in required_cl_tokens if tok not in txt]
    if missing_kpis:
        errors.append(f"MISSING_CHANGELOG_KPIS:{missing_kpis}")

    return {
        "gate": "changelog_v1_0_0_present_and_consistent",
        "passed": len(errors) == 0,
        "line_count": len(txt.splitlines()),
        "appsec_fixes_verified": len(APPSEC_FUZZER_FIX_IDS) - len(missing_fixes),
        "has_v2_0_0": "## [2.0.0]" in txt,
        "has_v1_0_0": "## [1.0.0]" in txt,
        "errors": errors,
    }


def compute_release_bundle_sha256(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Compute timestamp-invariant canonical SHA-256 fingerprint over frozen manifests, seals, and docs."""
    entries: list[dict[str, str]] = []
    missing: list[str] = []
    for rel in sorted(BUNDLE_CANONICAL_FILES):
        target = root / rel
        if not target.is_file():
            missing.append(rel)
            continue
        entries.append({"path": rel, "canonical_sha256": _canonical_file_sha256(target)})
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return {
        "release_bundle_sha256": digest,
        "file_count": len(entries),
        "missing_files": missing,
        "entries": entries,
    }


def gate_14_canonical_deterministic_release_bundle_sha256(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Gate 14: Verify canonical timestamp-invariant release_bundle_sha256 reproduces bit-identically."""
    run1 = compute_release_bundle_sha256(root)
    run2 = compute_release_bundle_sha256(root)
    errors: list[str] = []
    if run1["missing_files"]:
        errors.append(f"MISSING_BUNDLE_FILES:{run1['missing_files']}")
    if run1["release_bundle_sha256"] != run2["release_bundle_sha256"]:
        errors.append("NON_DETERMINISTIC_BUNDLE_SHA256")
    return {
        "gate": "canonical_deterministic_release_bundle_sha256",
        "passed": len(errors) == 0,
        "release_bundle_sha256": run1["release_bundle_sha256"],
        "file_count": run1["file_count"],
        "idempotent_match": run1["release_bundle_sha256"] == run2["release_bundle_sha256"],
        "errors": errors,
    }


def _render_summary_markdown(manifest: dict[str, Any]) -> str:
    lines = [
        f"# Complaint Pulse v{manifest['release_version']} — 14-Gate Release Summary",
        "",
        f"- **Generated (UTC):** `{manifest['generated_at_utc']}`",
        f"- **Overall Verdict:** **{'PASS (14/14 GATES)' if manifest['all_14_gates_passed'] else 'FAIL'}**",
        f"- **Smoke Test Executed:** `{not manifest['smoke_skipped']}` (`smoke_skipped={manifest['smoke_skipped']}`)",
        f"- **Canonical `release_bundle_sha256`:** `{manifest['release_bundle_sha256']}`",
        "",
        "| # | Gate | Status | Key Metric / Notes |",
        "|---:|---|---|---|",
    ]
    for idx, gate in enumerate(manifest["gates"], start=1):
        status = "PASS" if gate["passed"] else "FAIL"
        name = gate["gate"]
        if name == "model_manifests_intact":
            note = f"{gate['phase1_to_5_verified']}/{gate['phase1_to_5_expected']} v1, {gate['v2_verified']}/{gate['v2_expected']} v2.1, {gate['phase6_figures_verified']} P6 figs"
        elif name == "locked_test_and_leakage_6_of_6":
            note = f"{gate['locked_verified_count']}/3 locked `0o444`, leakage={gate['leakage_status']}"
        elif name == "phase7_8_9_master_seals_green":
            note = f"P7={gate['phase7_status']}, P8={gate['phase8_all_gates_passed']}, P9={gate['phase9_all_gates_passed']}"
        elif name == "all_figures_valid_high_res_png":
            note = f"{gate['figure_count']} PNGs valid via stdlib IHDR (width >= 1500 px)"
        elif name == "frontend_offline_zero_cdn_and_hygiene":
            note = f"{gate['asset_count']} assets ({gate['assets_gzip_kb']:.2f} KB gz), 0 CDN, 0 src hits"
        elif name == "zero_broken_links_and_balanced_fences":
            note = f"{gate['docs_checked']} docs, {len(gate['broken_links'])} broken, {len(gate['cdn_urls'])} CDN"
        elif name == "cross_doc_json_parity_and_structure":
            note = f"{gate['parity_tokens_checked']} tokens, {gate['latex_tables_present']}/{gate['latex_tables_expected']} LaTeX tables"
        elif name == "zero_raw_pii_across_all_docs_and_tables":
            note = f"{gate['raw_tokens_scanned']} tokens scanned across {gate['files_scanned']} files, {gate['match_count']} matches"
        elif name == "machine_portability_zero_absolute_paths":
            note = f"{gate['files_scanned']} files scanned, {gate['hit_count']} hits"
        elif name == "secret_scan_large_file_and_repo_hygiene":
            note = f"placeholders={len(gate['placeholder_hits'])}, stray={len(gate['stray_files'])}, creds={len(gate['credential_hits'])}, >10MB={len(gate['large_files'])}"
        elif name == "launcher_offline_preflight_and_hardened_smoke":
            note = f"preflight={gate['preflight_ok']}, smoke_skipped={gate['smoke_skipped']}, v1={gate['smoke_v1_ok']}, v2={gate['smoke_v2_ok']}"
        elif name == "static_ast_and_requirements_coverage_clean":
            note = f"{gate['files_scanned']} py files, AST={gate['ast_violation_count']}, missing_deps={len(gate['undeclared_deps'])}, PIL={len(gate['pil_imports'])}"
        elif name == "changelog_v1_0_0_present_and_consistent":
            note = f"{gate['line_count']} lines, {gate['appsec_fixes_verified']}/4 AppSec fixes"
        else:
            note = f"{gate['file_count']} canonical files, idempotent={gate['idempotent_match']}"
        lines.append(f"| {idx} | `{name}` | **{status}** | {note} |")
    lines.append("")
    return "\n".join(lines)


def run_all_gates(
    root: Path = PROJECT_ROOT,
    *,
    skip_smoke: bool = False,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Run all 14 fail-closed release gates and optionally persist JSON + Markdown outputs."""
    gates = [
        gate_1_model_manifests_intact(root),
        gate_2_locked_test_and_leakage_6_of_6(root),
        gate_3_phase7_8_9_master_seals_green(root),
        gate_4_all_figures_valid_high_res_png(root),
        gate_5_frontend_offline_zero_cdn_and_hygiene(root),
        gate_6_zero_broken_links_and_balanced_fences(root),
        gate_7_cross_doc_json_parity_and_structure(root),
        gate_8_zero_raw_pii_across_all_docs_and_tables(root),
        gate_9_machine_portability_zero_absolute_paths(root),
        gate_10_secret_scan_large_file_and_repo_hygiene(root),
        gate_11_launcher_offline_preflight_and_hardened_smoke(root, skip_smoke=skip_smoke),
        gate_12_static_ast_and_requirements_coverage_clean(root),
        gate_13_changelog_v1_0_0_present_and_consistent(root),
        gate_14_canonical_deterministic_release_bundle_sha256(root),
    ]
    all_passed = all(bool(g["passed"]) for g in gates)
    bundle_sha = str(gates[-1]["release_bundle_sha256"])

    manifest: dict[str, Any] = {
        "release_version": RELEASE_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "offline_mode": True,
        "smoke_skipped": bool(skip_smoke),
        "gates_passed": sum(1 for g in gates if g["passed"]),
        "gates_total": len(gates),
        "all_14_gates_passed": bool(all_passed),
        "release_bundle_sha256": bundle_sha,
        "gates": gates,
    }

    if write_outputs:
        out_dir = root / "results" / "tables"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "phase10_release_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )
        (out_dir / "phase10_release_summary.md").write_text(
            _render_summary_markdown(manifest),
            encoding="utf-8",
        )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Complaint Pulse v1.0.0 14-gate fail-closed offline release auditor."
    )
    parser.add_argument(
        "--skip-smoke",
        action="store_true",
        help="Skip live ephemeral --smoke-test --hardened probe (recorded honestly in manifest).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON manifest to stdout.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    args = parse_args(argv)
    manifest = run_all_gates(PROJECT_ROOT, skip_smoke=args.skip_smoke, write_outputs=True)
    if args.json:
        print(json.dumps(manifest, indent=2))
    else:
        print(
            f"RELEASE AUDIT v{manifest['release_version']}: "
            f"{manifest['gates_passed']}/{manifest['gates_total']} GATES "
            f"({'PASS' if manifest['all_14_gates_passed'] else 'FAIL'}) "
            f"| smoke_skipped={manifest['smoke_skipped']} "
            f"| bundle_sha256={manifest['release_bundle_sha256']}"
        )
        for idx, g in enumerate(manifest["gates"], start=1):
            st = "PASS" if g["passed"] else "FAIL"
            err = f" -> {g['errors']}" if g.get("errors") else ""
            print(f"  [{idx:02d}] {st} {g['gate']}{err}")
    return 0 if manifest["all_14_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
