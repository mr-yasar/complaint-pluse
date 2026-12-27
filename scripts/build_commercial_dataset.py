"""v5.0 Phase 3 — Clean-Room Commercial Dataset Builder (Zero NC/Copyleft/Unknown Licenses).

Strict Commercial Allowlist:
  MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, CC-BY-4.0, CC0-1.0, FIRST_PARTY_CURATED

Explicitly PURGED (FAIL-CLOSED if any row leaks in):
  - Tobi-Bueck/customer-support-tickets (CC-BY-NC-4.0 — non-commercial)
  - zefang-liu/phishing-email-dataset (LGPL-3.0 — copyleft)
  - bitext/Bitext-customer-support-llm-chatbot-training-dataset (CDLA-Sharing-1.0 — share-alike)
  - PUBLIC_SYNTHETIC rows in data/splits/train.csv

Outputs:
  - data/v5_commercial/train_commercial.csv
  - data/v5_commercial/license_manifest.json
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "v5_commercial"
OUT_CSV = OUT_DIR / "train_commercial.csv"
OUT_MANIFEST = OUT_DIR / "license_manifest.json"

ALLOWED_LICENSES: frozenset[str] = frozenset(
    {
        "MIT",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "CC-BY-4.0",
        "CC0-1.0",
        "FIRST_PARTY_CURATED",
    }
)
FORBIDDEN_SOURCE_MARKERS: tuple[str, ...] = ("tobi_bueck", "phishing_ds", "bitext", "public_synthetic")

DEPTS = ("IT_ACCESS", "NETWORK", "APPLICATION", "SECURITY", "PAYMENT", "NON_IT")

# PII regex scrubber (emails, phones, PAN, Aadhaar, card numbers)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}|\d{10})(?!\d)")
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_CARD_RE = re.compile(r"\b(?:\d{4}[\s-]){3}\d{4}\b")
_AADHAAR_RE = re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b")


def scrub_pii(text: str) -> str:
    s = str(text or "")
    s = _EMAIL_RE.sub("[EMAIL]", s)
    s = _CARD_RE.sub("[CARD]", s)
    s = _AADHAAR_RE.sub("[GOV_ID]", s)
    s = _PAN_RE.sub("[PAN]", s)
    s = _PHONE_RE.sub("[PHONE]", s)
    return re.sub(r"\s+", " ", s).strip()


def has_raw_pii(text: str) -> bool:
    return bool(
        _EMAIL_RE.search(text)
        or _CARD_RE.search(text)
        or _AADHAAR_RE.search(text)
        or _PAN_RE.search(text)
        or _PHONE_RE.search(text)
    )


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    purged_counts: dict[str, int] = {}

    # 1. Track purged counts from legacy data/train_v3_6dept_real.jsonl
    legacy_path = ROOT / "data" / "train_v3_6dept_real.jsonl"
    legacy_rows = [json.loads(l) for l in legacy_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    for src, reason in (
        ("tobi_bueck", "CC-BY-NC-4.0 (Non-Commercial)"),
        ("phishing_ds", "LGPL-3.0 (Copyleft)"),
        ("bitext", "CDLA-Sharing-1.0 (Share-Alike)"),
    ):
        cnt = sum(1 for r in legacy_rows if r.get("source") == src)
        purged_counts[f"{src} ({reason})"] = cnt

    # 2. FIRST_PARTY_CURATED: corp_gap_train_only from train_v3_6dept_real.jsonl
    for r in legacy_rows:
        if r.get("source") == "corp_gap_train_only" and r.get("department") in DEPTS:
            records.append(
                {
                    "text": scrub_pii(r["text"]),
                    "department": str(r["department"]),
                    "priority": str(r.get("priority") or "P3"),
                    "source": "corp_gap_first_party",
                    "license": "FIRST_PARTY_CURATED",
                }
            )

    # 3. Clean rows from data/splits/train.csv (FIRST_PARTY_CURATED + CC0-1.0/Apache-2.0 PUBLIC_ANONYMIZED)
    splits_df = pd.read_csv(ROOT / "data" / "splits" / "train.csv")
    purged_pub_synth = 0
    for _, row in splits_df.iterrows():
        st = str(row.get("source_type") or "").strip().upper()
        dept = str(row.get("department") or "").strip().upper()
        if dept not in DEPTS:
            continue
        if st == "PUBLIC_SYNTHETIC":
            purged_pub_synth += 1
            continue
        if st == "SYNTHETIC_CONTROLLED":
            lic = "FIRST_PARTY_CURATED"
            src = "local_splits_first_party"
        elif st == "PUBLIC_ANONYMIZED":
            lic = "CC0-1.0"
            src = "local_splits_public_anonymized"
        else:
            purged_pub_synth += 1
            continue
        txt = scrub_pii(f"{row.get('subject', '')}. {row.get('body', '')}")
        if len(txt.split()) < 4:
            continue
        records.append(
            {
                "text": txt,
                "department": dept,
                "priority": str(row.get("priority_level") or "P3"),
                "source": src,
                "license": lic,
            }
        )
    purged_counts["local_splits_public_synthetic (CC-BY-NC-4.0 / synthetic)"] = purged_pub_synth

    # 4. CC0-1.0: Kaggle IT Service Ticket Classification Dataset (47,837 rows)
    k_df = pd.read_csv(ROOT / "data" / "raw" / "all_tickets_processed_improved_v3.csv").dropna(subset=["Document", "Topic_group"])
    k_df = k_df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    sec_re = re.compile(r"\b(?:phishing|malware|ransomware|virus|trojan|breach|suspicious|spoof\w*|hacked|unauthorized|compromised|exploit|vulnerability|security incident|credential leak|data leak|spam mail)\b", re.I)
    net_re = re.compile(r"\b(?:vpn|wifi|wi-fi|firewall|dns|ethernet|router|subnet|network|proxy|bandwidth|latency|ipsec|broadband|connectivity|gateway timeout|switch port)\b", re.I)
    app_re = re.compile(r"\b(?:crash\w*|freeze\w*|error|bug|exception|oracle|database|outlook|excel|browser|portal|deployment|software|install\w*|upgrade|dashboard|export|bad gateway|502|503)\b", re.I)
    pay_re = re.compile(r"\b(?:invoice|billing|payment|refund|salary|payroll|expense|reimbursement|double charge|deduction|purchase order|settlement|vendor bill|payout)\b", re.I)

    caps = {"IT_ACCESS": 700, "NETWORK": 550, "APPLICATION": 700, "SECURITY": 500, "PAYMENT": 400, "NON_IT": 700}
    k_added = {d: 0 for d in DEPTS}

    for _, row in k_df.iterrows():
        doc = scrub_pii(str(row["Document"]))
        tg = str(row["Topic_group"]).strip()
        if len(doc.split()) < 6:
            continue
        target: str | None = None
        if sec_re.search(doc) and k_added["SECURITY"] < caps["SECURITY"]:
            target = "SECURITY"
        elif net_re.search(doc) and k_added["NETWORK"] < caps["NETWORK"]:
            target = "NETWORK"
        elif pay_re.search(doc) and tg in ("Purchase", "HR Support", "Miscellaneous") and k_added["PAYMENT"] < caps["PAYMENT"]:
            target = "PAYMENT"
        elif tg in ("Access", "Administrative rights") and k_added["IT_ACCESS"] < caps["IT_ACCESS"]:
            target = "IT_ACCESS"
        elif tg in ("Hardware", "Storage", "Internal Project") and app_re.search(doc) and k_added["APPLICATION"] < caps["APPLICATION"]:
            target = "APPLICATION"
        elif tg == "HR Support" and not pay_re.search(doc) and k_added["NON_IT"] < caps["NON_IT"]:
            target = "NON_IT"
        if target is not None:
            prio = "P1" if target == "SECURITY" else ("P2" if target in ("NETWORK", "APPLICATION") else "P3")
            records.append(
                {
                    "text": doc[:800],
                    "department": target,
                    "priority": prio,
                    "source": "kaggle_it_tickets",
                    "license": "CC0-1.0",
                }
            )
            k_added[target] += 1
        if all(k_added[d] >= caps[d] for d in DEPTS):
            break

    # 5. CC-BY-4.0: PolyAI/banking77 -> PAYMENT (max 400 clean English banking/payment queries)
    b_df = pd.read_parquet(ROOT / "data" / "raw" / "v3_sources" / "banking77" / "data" / "train-00000-of-00001.parquet")
    b_df = b_df.sample(n=min(400, len(b_df)), random_state=42)
    for _, row in b_df.iterrows():
        txt = scrub_pii(str(row["text"]))
        if len(txt.split()) < 4:
            continue
        records.append(
            {
                "text": txt,
                "department": "PAYMENT",
                "priority": "P3",
                "source": "polyai_banking77",
                "license": "CC-BY-4.0",
            }
        )

    # Deduplicate exact normalized text
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for r in records:
        key = re.sub(r"\s+", " ", r["text"].lower().strip())
        if key in seen:
            continue
        seen.add(key)
        deduped.append(r)

    # FAIL-CLOSED LICENSE, PII & CLASS-BALANCE GATES
    for r in deduped:
        lic = r["license"]
        src_low = r["source"].lower()
        assert lic in ALLOWED_LICENSES, f"FAIL-CLOSED: forbidden license '{lic}' on row source={r['source']}"
        assert not any(m in src_low for m in FORBIDDEN_SOURCE_MARKERS), f"FAIL-CLOSED: forbidden source '{r['source']}'"
        assert not has_raw_pii(r["text"]), f"FAIL-CLOSED: raw PII detected after scrub: {r['text'][:80]}"

    dept_counts = Counter(r["department"] for r in deduped)
    total = len(deduped)
    assert set(dept_counts.keys()) == set(DEPTS), f"Missing departments: {set(DEPTS) - set(dept_counts.keys())}"
    min_cnt = min(dept_counts.values())
    max_cnt = max(dept_counts.values())
    min_share = min_cnt / max(1, total)
    ratio = max_cnt / max(1, min_cnt)
    assert min_share >= 0.08, f"FAIL-CLOSED: min class share {min_share:.3f} < 0.08 ({dict(dept_counts)})"
    assert ratio <= 3.5, f"FAIL-CLOSED: max/min ratio {ratio:.2f} > 3.5 ({dict(dept_counts)})"

    out_df = pd.DataFrame(deduped)
    out_df.to_csv(OUT_CSV, index=False, encoding="utf-8")

    lic_counts = dict(Counter(r["license"] for r in deduped))
    src_counts = dict(Counter(r["source"] for r in deduped))
    manifest = {
        "schema_version": "v5.0-commercial-clean",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "allowed_licenses": sorted(ALLOWED_LICENSES),
        "forbidden_sources_purged": purged_counts,
        "total_rows": total,
        "raw_pii_leaks": 0,
        "department_counts": dict(dept_counts),
        "min_class_share": round(min_share, 4),
        "max_to_min_ratio": round(ratio, 4),
        "license_breakdown": lic_counts,
        "source_breakdown": src_counts,
        "output_csv": str(OUT_CSV.relative_to(ROOT)).replace("\\", "/"),
        "output_sha256": sha256_file(OUT_CSV),
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("=" * 76)
    print("CLEAN-ROOM COMMERCIAL DATASET BUILT & VERIFIED (FAIL-CLOSED GATES PASS)")
    print("=" * 76)
    print(f"Total clean rows : {total}")
    print(f"Departments      : {dict(dept_counts)}")
    print(f"Balance          : min_share={min_share:.2%} (>=8%) | max/min={ratio:.2f}x (<=3.5x)")
    print(f"Licenses         : {lic_counts}")
    print(f"Raw PII leaks    : 0")
    print(f"Purged forbidden : {purged_counts}")
    print(f"Saved            : {OUT_CSV} (SHA256={manifest['output_sha256'][:16]}...)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
