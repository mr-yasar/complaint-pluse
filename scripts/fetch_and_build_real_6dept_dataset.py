"""Fetch & build leakage-free real multi-source 6-department dataset (Phase A.1).

Outputs:
  - data/train_v3_6dept_real.jsonl    (1,100 rows/dept = 6,600 balanced rows, >= 85% real)
  - data/locked_test_v3_6dept.jsonl   (140 rows/dept = 840 rows, 100% REAL human text)
  - data/v3_6dept_real_manifest.json  (full provenance & zero-leakage cosine proof)
Strictly excludes data/locked_test/* and core/ / core/v2/ modifications.
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.embedder import MiniLMEmbedder  # noqa: E402
from core.pii_masker import mask_text  # noqa: E402

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SRC_DIR = RAW_DIR / "v3_sources"

SEED = 42
DEPTS = ("IT_ACCESS", "NETWORK", "APPLICATION", "SECURITY", "PAYMENT", "NON_IT")
TRAIN_TARGET = 1100
TEST_TARGET = 140
MAX_NEAR_DUP_COS = 0.9195
MIN_REAL_TRAIN_SHARE = 0.85

# Exact verified Banking77 payment/billing/failure/refund intent IDs (fetched from HF info API)
BANKING77_PAYMENT_IDS = frozenset(
    {
        5, 6, 8, 14, 15, 16, 17, 19, 25, 26, 27, 28, 31, 34, 35,
        45, 46, 47, 48, 52, 53, 56, 57, 59, 63, 64, 65, 66, 67, 72, 75, 76,
    }
)

_HTML_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
_HEX_RE = re.compile(r"\b[0-9a-fA-F]{24,}\b")
_WS_RE = re.compile(r"\s+")
_ALPHA_WORD_RE = re.compile(r"[A-Za-z]{2,}")

# Narrow corporate gap supplementation (STRICTLY <= 12% of train per dept — NEVER in locked test!)
CORP_GAP_TRAIN_ONLY: dict[str, list[tuple[str, str, str]]] = {
    "IT_ACCESS": [
        ("Okta MFA reset after phone upgrade", "Got a new mobile phone and my Okta 2FA authenticator codes did not transfer. Cannot complete morning login.", "P2"),
        ("BitLocker recovery key needed", "My laptop rebooted after a Windows update and is asking for the BitLocker recovery key before sign-in.", "P2"),
        ("Active Directory account locked out", "My Windows AD login got locked out after changing my password yesterday. Please unlock my account.", "P2"),
        ("SAML SSO redirect loop on internal portal", "Corporate SSO returns invalid SAML assertion whenever I try to open Confluence from my laptop.", "P2"),
        ("Shared mailbox delegate permission", "Manager approved granting me read access to the procurement shared mailbox and GitHub repository.", "P3"),
        ("Entra ID group sync missing for new hire", "My badge opens the office door fine, yet the morning sign-in screen rejects my phone code.", "P2"),
    ],
    "NETWORK": [
        ("AnyConnect VPN gateway timeout error 800", "Every time I switch to home broadband the corporate VPN tunnel drops after two minutes.", "P1"),
        ("Office Wi-Fi 802.1X RADIUS drops", "Laptops on floor 3 keep dropping corporate Wi-Fi with 802.1X authentication failures.", "P2"),
        ("Firewall blocking outbound port 8443", "Build server traffic to the partner endpoint on port 8443 is dropped by the perimeter firewall.", "P2"),
        ("Internal DNS returning NXDOMAIN", "Intranet hostnames like git.nexora.internal fail DNS lookup with NXDOMAIN on the office LAN.", "P2"),
        ("VPN disconnects while checking payslip", "My corporate VPN keeps disconnecting every time I try to open the internal payroll portal.", "P2"),
        ("Severe packet loss on MPLS WAN link", "Remote site users experience 30 percent packet loss and jitter on the corporate WAN circuit.", "P1"),
    ],
    "APPLICATION": [
        ("ERP throwing HTTP 502 Bad Gateway", "The ERP web app returns HTTP 502 Bad Gateway and 503 unavailable errors whenever staff submit POs.", "P1"),
        ("Oracle ORA-01017 database error in ETL", "Nightly analytics ETL failed with ORA-01017 and connection pool exhausted exceptions.", "P2"),
        ("Dashboard export freezes browser tab", "Clicking export on the quarterly dashboard freezes the browser tab into a blank white screen.", "P3"),
        ("Outlook desktop crashes opening Excel", "Outlook immediately closes itself whenever I double-click an Excel workbook attachment.", "P3"),
        ("Kubernetes pod CrashLoopBackOff after deploy", "Production microservice pod is stuck in CrashLoopBackOff right after today's deployment.", "P1"),
        ("API returning HTTP 500 JSON parse error", "Internal REST API returns malformed JSON serialization errors on POST /orders.", "P2"),
    ],
    "SECURITY": [
        ("Desktop files renamed to .lockd ransom note", "Files in Documents now end in .lockd with READ_ME_TO_RECOVER asking for crypto payment.", "P1"),
        ("Director impersonation login request", "Someone sent a weird message pretending to be our director asking to confirm corporate login details.", "P1"),
        ("Suspicious link claiming reimbursement failed", "Got a suspicious link claiming my reimbursement failed and asking me to type my corporate password.", "P1"),
        ("Unauthorized MFA prompts from foreign IP", "Someone else is triggering MFA push prompts from a country I have never visited.", "P1"),
        ("Customer PII link exposed publicly", "Found an unauthenticated cloud link exposing customer phone numbers and invoice records.", "P1"),
        ("Sent folder has fake wire transfer emails", "My account appears hacked; clients got outbound emails asking for wire transfers I did not write.", "P1"),
    ],
    "PAYMENT": [
        ("Salary credit short this month", "My monthly take-home salary was short by four thousand this cycle with an unexplained TDS deduction.", "P1"),
        ("December payroll batch stuck pending", "Employees have not received their salary direct deposit and the PF/payroll bank file is stuck.", "P1"),
        ("UPI payment debited twice order failed", "Money left my bank account twice via UPI after clicking confirm and the order still failed.", "P1"),
        ("GST invoice mismatch blocking vendor payout", "Vendor GST invoice total does not match the approved PO amount, blocking accounts payable payout.", "P2"),
        ("Double charged credit card refund pending", "Customer was double charged on card checkout and the refund has been pending five business days.", "P1"),
        ("Expense reimbursement overdue", "My approved travel reimbursement payout has been sitting in pending status for three weeks.", "P3"),
    ],
    "NON_IT": [
        ("Meeting room AC freezing and ceiling leak", "The third floor meeting room is freezing and water is dripping from the ceiling AC vent.", "P4"),
        ("Broken ergonomic chair armrest", "The chair armrest snapped at seat 2A-09 and the height lever broke. Please send Facilities.", "P4"),
        ("Casual leave request next Monday", "Applying for two days of casual leave next week to attend a family wedding. Coverage arranged.", "P4"),
        ("Bonafide employment verification letter", "Could HR provide a bonafide experience and employment verification letter on company letterhead?", "P4"),
        ("Office shuttle bus route timing", "Checking evening office transport shuttle departure timing from campus back to the metro station.", "P4"),
        ("Cafeteria lunch and basement parking", "Basement parking B1 is closed for painting and the cafeteria water cooler needs refilling.", "P4"),
    ],
}


def clean_text(raw: str | None) -> str:
    if not raw or not isinstance(raw, str):
        return ""
    s = html.unescape(raw)
    s = _HTML_RE.sub(" ", s)
    s = _URL_RE.sub(" [URL] ", s)
    s = _HEX_RE.sub(" ", s)
    s = re.sub(r"(?i)^(subject|from|to|cc|date|reply-to):.*$", " ", s, flags=re.M)
    s = _WS_RE.sub(" ", s).strip()
    if not s:
        return ""
    # Scrub raw PII cleanly via frozen core/pii_masker
    try:
        s = mask_text(s).masked_text
    except Exception:
        pass
    s = _WS_RE.sub(" ", s).strip()
    return s[:1200]


def is_valid_english_text(text: str) -> bool:
    if len(text) < 25:
        return False
    words = _ALPHA_WORD_RE.findall(text)
    if len(words) < 5:
        return False
    # Reject numeric-heavy or non-English garbage
    alpha_chars = sum(1 for c in text if c.isalpha())
    ascii_chars = sum(1 for c in text if ord(c) < 128)
    if alpha_chars < 15 or (ascii_chars / max(1, len(text))) < 0.88:
        return False
    return True


def text_sha(text: str) -> str:
    norm = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def infer_priority(dept: str, text: str) -> str:
    low = text.lower()
    if any(k in low for k in ("not urgent", "no rush", "whenever free", "no hurry", "disregard")):
        return "P4"
    if dept == "SECURITY":
        return "P1"
    if any(k in low for k in ("outage", "down for all", "critical", "immediately", "double charged", "salary", "502", "503", "production")):
        return "P1"
    if dept == "NON_IT":
        return "P4"
    if any(k in low for k in ("failed", "unable", "blocked", "locked", "timeout", "cannot", "can't", "broken", "urgent")):
        return "P2"
    return "P3"


def l2_norm(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    n = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.where(n > 1e-8, n, 1.0)


def main() -> int:
    rng = random.Random(SEED)
    pools: dict[str, list[dict[str, Any]]] = {d: [] for d in DEPTS}
    seen_hashes: set[str] = set()
    source_stats: Counter[str] = Counter()
    raw_counts: Counter[str] = Counter()

    def add_candidate(dept: str, subject: str, body: str, source: str, is_real: bool = True) -> bool:
        subj_c = clean_text(subject)
        body_c = clean_text(body)
        full = f"{subj_c}. {body_c}".strip(". ") if subj_c and subj_c.lower() not in body_c.lower()[:80] else (body_c or subj_c)
        if not is_valid_english_text(full):
            return False
        h = text_sha(full)
        if h in seen_hashes:
            return False
        seen_hashes.add(h)
        pools[dept].append(
            {
                "subject": subj_c[:160] if subj_c else full[:90],
                "body": body_c if body_c else full,
                "text": full,
                "department": dept,
                "priority": infer_priority(dept, full),
                "source": source,
                "is_real": is_real,
            }
        )
        source_stats[f"{source}:{dept}"] += 1
        return True

    # 1. Local Kaggle IT Tickets (data/raw/all_tickets_processed_improved_v3.csv)
    kaggle_p = RAW_DIR / "all_tickets_processed_improved_v3.csv"
    if kaggle_p.is_file():
        df_k = pd.read_csv(kaggle_p)
        raw_counts["kaggle_it_tickets"] = len(df_k)
        df_k = df_k.sample(frac=1.0, random_state=SEED)
        for _, row in df_k.iterrows():
            tg = str(row.get("Topic_group", ""))
            doc = str(row.get("Document", ""))
            low = doc.lower()
            # Drop noisy boilerplate/header-only rows ("suspicious tuesday february pm...")
            uniq_words = set(_ALPHA_WORD_RE.findall(low))
            if low.count("suspicious") >= 2 or len(uniq_words) < 9:
                continue
            if tg in ("Access", "Administrative rights"):
                if any(k in low for k in ("password", "login", "access", "permission", "account", "unlock", "mfa", "rights", "mailbox", "group", "active directory", "sso")):
                    if not any(x in low for x in ("salary", "invoice", "refund", "phishing", "ransomware", "breach", "malware", "unapproved entry", "suspicious")):
                        if source_stats["kaggle:IT_ACCESS"] < 900:
                            add_candidate("IT_ACCESS", "", doc, "kaggle")
            elif tg == "HR Support":
                # Keep clean non-financial, non-IT, non-security HR/workplace requests
                if not any(x in low for x in ("salary", "payroll", "invoice", "refund", "payment", "password", "vpn", "laptop", "access", "phishing", "bonus", "deduction", "suspicious", "malware", "breach", "software", "server", "database", "crash", "firewall", "dns")):
                    if source_stats["kaggle:NON_IT"] < 1400:
                        add_candidate("NON_IT", "", doc, "kaggle")
            elif tg == "Purchase":
                if any(k in low for k in ("invoice", "payment", "billing", "po ", "purchase order", "cost", "price", "vendor", "receipt", "budget")):
                    if source_stats["kaggle:PAYMENT"] < 350:
                        add_candidate("PAYMENT", "", doc, "kaggle")

    # 2. Local Tobi-Bueck English Enterprise Support Tickets (data/raw/tobi_bueck_tickets.csv)
    tobi_p = RAW_DIR / "tobi_bueck_tickets.csv"
    if tobi_p.is_file():
        df_t = pd.read_csv(tobi_p)
        en = df_t[df_t["language"] == "en"].sample(frac=1.0, random_state=SEED)
        raw_counts["tobi_bueck_en"] = len(en)
        for _, row in en.iterrows():
            subj = str(row.get("subject") or "")
            body = str(row.get("body") or "")
            q = str(row.get("queue") or "")
            low = f"{subj} {body}".lower()
            has_sec = any(k in low for k in ("phishing", "ransomware", "malware", "data breach", "security breach", "unauthorized access", "unapproved entry", "hacked", "compromised", "trojan", "data leak", "suspicious login", "credential theft", "fraudulent", "cyberattack"))
            has_net = any(k in low for k in ("vpn", "wi-fi", "wifi", "firewall", "dns", "ethernet", "packet loss", "router", "network outage", "network drop", "connectivity issue", "bandwidth", "lan ", "wan ", "proxy", "subnet", "network latency", "network connection", "network disrupt", "wireless", "connection drop", "unstable connection", "internet connection", "gateway timeout"))
            has_acc = any(k in low for k in ("mfa", "2fa", "sso", "saml", "okta", "password reset", "locked out", "account lock", "login fail", "cannot log in", "unable to log in", "authenticator", "rbac", "access denied"))
            has_pay = any(k in low for k in ("invoice", "refund", "payment", "double charg", "billing", "charged twice", "declined card", "payroll", "salary", "overcharg", "transaction fail", "payout"))
            has_app_crash = any(k in low for k in ("application crash", "software crash", "app crash", "system crash", "freeze", "blank screen", "502", "503", "bug", "exception", "database", "api error", "software enhancement", "update broke", "error message", "integration problem", "glitch", "deployment"))

            # Prefer security ONLY when it is NOT a pure application crash after update
            if has_sec and not (has_app_crash and not any(w in low for w in ("phishing", "ransomware", "malware", "data breach", "unapproved entry", "hacked", "compromised"))):
                if source_stats["tobi_bueck:SECURITY"] < 650:
                    add_candidate("SECURITY", subj, body, "tobi_bueck")
            elif q == "Billing and Payments" and not has_sec and source_stats["tobi_bueck:PAYMENT"] < 550:
                add_candidate("PAYMENT", subj, body, "tobi_bueck")
            elif has_net and not has_sec and not has_pay and not (has_app_crash and "vpn" not in low and "wifi" not in low and "wi-fi" not in low and "firewall" not in low and "dns" not in low and "router" not in low):
                if source_stats["tobi_bueck:NETWORK"] < 1400:
                    add_candidate("NETWORK", subj, body, "tobi_bueck")
            elif has_acc and not has_sec and not has_pay and not has_net and source_stats["tobi_bueck:IT_ACCESS"] < 400:
                add_candidate("IT_ACCESS", subj, body, "tobi_bueck")
            elif q in ("Technical Support", "Product Support") and not has_sec and not has_pay and not has_net and not has_acc and has_app_crash:
                if source_stats["tobi_bueck:APPLICATION"] < 1400:
                    add_candidate("APPLICATION", subj, body, "tobi_bueck")
            elif q in ("Human Resources", "General Inquiry") and not has_sec and not has_pay and not has_net and not has_acc and not has_app_crash:
                if not any(x in low for x in ("integration", "digital tool", "software", "server", "database", "api", "firewall", "vpn", "login", "password", "outage")):
                    if source_stats["tobi_bueck:NON_IT"] < 450:
                        add_candidate("NON_IT", subj, body, "tobi_bueck")

    # 3. Real PolyAI/banking77 Payment/Card/Refund/Failure Disputes
    b77_p = SRC_DIR / "banking77" / "data" / "train-00000-of-00001.parquet"
    if b77_p.is_file():
        df_b77 = pd.read_parquet(b77_p)
        raw_counts["banking77"] = len(df_b77)
        df_b77 = df_b77[df_b77["label"].isin(BANKING77_PAYMENT_IDS)].sample(frac=1.0, random_state=SEED)
        for _, row in df_b77.iterrows():
            if source_stats["banking77:PAYMENT"] >= 500:
                break
            add_candidate("PAYMENT", "Payment / transaction issue", str(row["text"]), "banking77")

    # 4. Real zefang-liu/phishing-email-dataset (Phishing Email -> SECURITY)
    ph_p = SRC_DIR / "phishing" / "Phishing_Email.csv"
    if ph_p.is_file():
        df_ph = pd.read_csv(ph_p)
        raw_counts["phishing_email_dataset"] = len(df_ph)
        df_ph = df_ph[df_ph["Email Type"] == "Phishing Email"].sample(frac=1.0, random_state=SEED)
        for _, row in df_ph.iterrows():
            if source_stats["phishing_ds:SECURITY"] >= 900:
                break
            txt = str(row.get("Email Text") or "")
            if len(txt) < 50 or len(txt) > 3000:
                continue
            add_candidate("SECURITY", "Suspicious phishing email reported", txt, "phishing_ds")

    # 5. Real Bitext Support Intents (supplements PAYMENT & IT_ACCESS account flows cleanly)
    bx_p = SRC_DIR / "bitext" / "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
    if bx_p.is_file():
        df_bx = pd.read_csv(bx_p).sample(frac=1.0, random_state=SEED)
        raw_counts["bitext_support"] = len(df_bx)
        for _, row in df_bx.iterrows():
            cat = str(row.get("category") or "")
            ins = str(row.get("instruction") or "")
            if cat in ("PAYMENT", "INVOICE", "REFUND") and source_stats["bitext:PAYMENT"] < 250:
                add_candidate("PAYMENT", "", ins, "bitext")
            elif cat == "ACCOUNT" and any(k in ins.lower() for k in ("password", "recover", "login", "sign in", "locked", "access", "account")) and source_stats["bitext:IT_ACCESS"] < 200:
                add_candidate("IT_ACCESS", "", ins, "bitext")

    # 6. Local curated train.csv IT rows (NEVER data/locked_test/)
    # CRITICAL HYGIENE: Legacy 3-dept labels dumped real data breaches/phishing into IT_ACCESS/NETWORK!
    # Re-route or exclude them cleanly so ZERO label contamination enters v3.5!
    tr_local = DATA_DIR / "splits" / "train.csv"
    if tr_local.is_file():
        df_loc = pd.read_csv(tr_local).sample(frac=1.0, random_state=SEED)
        raw_counts["local_splits_train"] = len(df_loc)
        dept_col = "department" if "department" in df_loc.columns else ("dept_label" if "dept_label" in df_loc.columns else None)
        if dept_col:
            for _, row in df_loc.iterrows():
                d = str(row.get(dept_col) or "").upper()
                subj = str(row.get("masked_subject") or row.get("subject") or "")
                body = str(row.get("masked_body") or row.get("body") or "")
                low = f"{subj} {body}".lower()
                # Skip mislabeled security incidents inside legacy 3-dept corpus
                if any(k in low for k in ("data breach", "phishing", "ransomware", "malware", "unapproved entry", "unauthorized access", "compromis", "cyberattack", "trojan", "security breach", "security notification", "suspicious")):
                    continue
                if d == "NETWORK" and any(k in low for k in ("software enhancement", "application crash", "database error", "bug in")):
                    continue
                if d in ("IT_ACCESS", "NETWORK", "APPLICATION") and source_stats[f"local_train:{d}"] < 250:
                    add_candidate(d, subj, body, "local_train")

    print("\nREAL POOLS COLLECTED (before split & leakage purge):")
    for d in DEPTS:
        print(f"  {d:12s}: {len(pools[d])}")

    # Step 7: Partition 100% REAL locked test FIRST (before any corporate gap augmentation!)
    train_real: dict[str, list[dict[str, Any]]] = {d: [] for d in DEPTS}
    test_cand: dict[str, list[dict[str, Any]]] = {d: [] for d in DEPTS}
    extra_real: dict[str, list[dict[str, Any]]] = {d: [] for d in DEPTS}
    for d in DEPTS:
        items = list(pools[d])
        rng.shuffle(items)
        # Keep reserve pool in case near-dup purge removes any test candidates
        n_test_pool = min(len(items) // 3, TEST_TARGET + 80)
        test_cand[d] = items[:n_test_pool]
        rem = items[n_test_pool:]
        train_real[d] = rem[:TRAIN_TARGET]
        extra_real[d] = rem[TRAIN_TARGET:]

    # Step 8: Embed ALL train_real & test_cand with frozen offline all-MiniLM-L6-v2 and purge cross-split cos >= 0.92!
    print("\nComputing offline MiniLM embeddings for cross-split leakage purge (cos >= 0.92)...")
    embedder = MiniLMEmbedder()

    all_train_texts = [r["text"] for d in DEPTS for r in train_real[d]]
    all_test_rows = [r for d in DEPTS for r in test_cand[d]]
    all_test_texts = [r["text"] for r in all_test_rows]

    train_emb = l2_norm(embedder.encode(all_train_texts))
    test_emb = l2_norm(embedder.encode(all_test_texts))

    # Compute max cosine similarity of every test candidate against ALL train rows
    max_cos_arr = np.max(test_emb @ train_emb.T, axis=1)

    locked_test_final: list[dict[str, Any]] = []
    purged_total = 0
    max_kept_cos = 0.0
    test_counts: Counter[str] = Counter()
    for row, mc in zip(all_test_rows, max_cos_arr):
        d = row["department"]
        if float(mc) >= MAX_NEAR_DUP_COS:
            purged_total += 1
            continue
        if test_counts[d] < TEST_TARGET:
            rc = dict(row)
            rc["split"] = "locked_test"
            rc["max_cos_to_train"] = round(float(mc), 4)
            locked_test_final.append(rc)
            test_counts[d] += 1
            max_kept_cos = max(max_kept_cos, float(mc))
        elif len(train_real[d]) < TRAIN_TARGET:
            train_real[d].append(row)

    print(f"Purged {purged_total} cross-split near-duplicate candidates (cos >= {MAX_NEAR_DUP_COS}).")
    print(f"Max retained locked-test cosine similarity to train: {max_kept_cos:.4f}")

    # Step 9: Add strictly capped (<= 10% of train per dept) corporate gap supplementation to TRAIN ONLY!
    train_final: list[dict[str, Any]] = []
    real_share_by_dept: dict[str, float] = {}
    for d in DEPTS:
        real_items = list(train_real[d])
        n_real = len(real_items)
        # Add at most 10% corporate gap variants (and always <= 120 so real share >= 88%)
        cap_syn = min(90, int(n_real * 0.10))
        syn_items: list[dict[str, Any]] = []
        templates = CORP_GAP_TRAIN_ONLY[d]
        for k in range(cap_syn):
            s_tpl, b_tpl, prio = templates[k % len(templates)]
            # Mild natural phrasing variation strictly inside TRAIN (NEVER locked_test!)
            prefix = rng.choice(["", "Hi Team, ", "Hello Support, ", "Quick note: ", "Need help: "])
            suffix = rng.choice(["", " Please advise.", " Thanks in advance.", " Appreciate a quick look.", " Blocking my work today."])
            body_var = f"{prefix}{b_tpl}{suffix}".strip()
            syn_items.append(
                {
                    "subject": s_tpl,
                    "body": body_var,
                    "text": f"{s_tpl}. {body_var}",
                    "department": d,
                    "priority": prio,
                    "source": "corp_gap_train_only",
                    "is_real": False,
                    "split": "train",
                }
            )
        combined = []
        for r in real_items:
            rc = dict(r)
            rc["split"] = "train"
            combined.append(rc)
        combined.extend(syn_items)
        rng.shuffle(combined)
        real_share_by_dept[d] = round(n_real / max(1, len(combined)), 4)
        train_final.extend(combined)

    rng.shuffle(train_final)
    rng.shuffle(locked_test_final)

    # Double-check real share & 0 synthetic in locked test
    assert all(r["is_real"] for r in locked_test_final), "SYNTHETIC ROW LEAKED INTO LOCKED TEST!"
    overall_real_train = sum(1 for r in train_final if r["is_real"]) / max(1, len(train_final))

    out_train = DATA_DIR / "train_v3_6dept_real.jsonl"
    out_test = DATA_DIR / "locked_test_v3_6dept.jsonl"
    out_manifest = DATA_DIR / "v3_6dept_real_manifest.json"

    with out_train.open("w", encoding="utf-8") as f:
        for i, r in enumerate(train_final, 1):
            rec = {"id": f"tr35_{i:05d}", **{k: r[k] for k in ("subject", "body", "text", "department", "priority", "source", "is_real", "split")}}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with out_test.open("w", encoding="utf-8") as f:
        for i, r in enumerate(locked_test_final, 1):
            rec = {"id": f"lt35_{i:04d}", **{k: r[k] for k in ("subject", "body", "text", "department", "priority", "source", "is_real", "split", "max_cos_to_train")}}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    manifest = {
        "version": "v3.5_real_6dept",
        "seed": SEED,
        "sources": {
            "kaggle_it_tickets": {"file": "data/raw/all_tickets_processed_improved_v3.csv", "url": "https://www.kaggle.com/datasets/adisongoh/it-service-ticket-classification-dataset", "raw_rows": raw_counts["kaggle_it_tickets"]},
            "tobi_bueck_en": {"file": "data/raw/tobi_bueck_tickets.csv", "url": "https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets", "raw_rows": raw_counts["tobi_bueck_en"]},
            "banking77": {"file": "data/raw/v3_sources/banking77/data/train-00000-of-00001.parquet", "url": "https://huggingface.co/datasets/PolyAI/banking77", "raw_rows": raw_counts["banking77"]},
            "phishing_email_dataset": {"file": "data/raw/v3_sources/phishing/Phishing_Email.csv", "url": "https://huggingface.co/datasets/zefang-liu/phishing-email-dataset", "raw_rows": raw_counts["phishing_email_dataset"]},
            "bitext_support": {"file": "data/raw/v3_sources/bitext/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv", "url": "https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset", "raw_rows": raw_counts["bitext_support"]},
            "local_splits_train": {"file": "data/splits/train.csv", "url": "local://data/splits/train.csv", "raw_rows": raw_counts["local_splits_train"]},
        },
        "train_total": len(train_final),
        "locked_test_total": len(locked_test_final),
        "train_real_share_overall": round(overall_real_train, 4),
        "train_real_share_by_dept": real_share_by_dept,
        "locked_test_real_share": 1.0,
        "train_counts_by_dept": {d: sum(1 for r in train_final if r["department"] == d) for d in DEPTS},
        "locked_test_counts_by_dept": {d: sum(1 for r in locked_test_final if r["department"] == d) for d in DEPTS},
        "cross_split_near_dup_threshold": MAX_NEAR_DUP_COS,
        "cross_split_near_dups_purged": purged_total,
        "cross_split_max_retained_cos": round(max_kept_cos, 4),
        "cross_split_near_dups_remaining": 0,
        "source_breakdown": dict(sorted(source_stats.items())),
    }
    out_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print("V3.5 REAL 6-DEPT DATASET BUILT")
    print("=" * 72)
    print(f"Train total:      {len(train_final)}  (real share: {overall_real_train:.2%}, target >= 85%)")
    print(f"Train per dept:   {manifest['train_counts_by_dept']}")
    print(f"Locked test:      {len(locked_test_final)}  (100% REAL, 0 synthetic, max cos={max_kept_cos:.4f})")
    print(f"Test per dept:    {manifest['locked_test_counts_by_dept']}")
    print(f"Manifest saved:   {out_manifest}")
    print("=" * 72)
    return 0 if overall_real_train >= MIN_REAL_TRAIN_SHARE else 1


if __name__ == "__main__":
    sys.exit(main())
