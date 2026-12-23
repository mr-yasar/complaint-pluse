# Complaint Pulse — Human Annotation Guidelines (v5.1)

**Fixed Department Classes:** `IT_ACCESS` | `NETWORK` | `APPLICATION` | `NON_IT`  
**Fixed Priority Levels:** `P1` | `P2` | `P3` | `P4`

---

## 1. Department Taxonomy & The 4 Exact Boundary Rules

Assign exactly **one** primary department per email by strictly following these 4 boundary rules:

1. **Authentication / Access vs. In-App Behaviour**
   - **`IT_ACCESS`**: Login failures, password resets, locked accounts, expired credentials, SSO/SAML errors, MFA token/authenticator failures, role or permission grants.
   - **`APPLICATION`**: Post-login crashes, HTTP 500s, UI freezes, broken forms/reports, data sync errors, software bugs, or client install failures.
2. **VPN Split by Root Cause**
   - **`APPLICATION`**: VPN desktop client installation, upgrade, or software crash before connection.
   - **`NETWORK`**: VPN tunnel drops, packet loss, slow throughput, DNS resolution failure, Wi-Fi/LAN outage, or internal routing/firewall timeout.
   - **`IT_ACCESS`**: VPN connection rejected due to Active Directory password, MFA challenge, or missing VPN access group.
3. **Multi-Issue Emails (`is_multi_issue = 1`)**
   - Assign the department of the **first blocker** preventing the user from proceeding (e.g., *"My account is locked and also Outlook crashes"* → `IT_ACCESS`) and set `is_multi_issue = 1`. Single-issue emails get `is_multi_issue = 0`.
4. **IT-Adjacent Business & Noise (`NON_IT`)**
   - **`NON_IT`**: Vendor software invoices, HR laptop procurement requests, IT budget/PO approvals, security/compliance training notices, facilities requests, newsletters, and spam.
   - Mark `is_hard_negative = 1` when an email uses IT vocabulary (software, laptop, server, license) but is purely administrative/financial/HR rather than an IT support complaint.

---

## 2. Priority Rubric (`P1`–`P4`)

Score priority using the weighted composite rubric:

`Priority Score = 0.45 * Impact + 0.35 * Urgency + 0.20 * AffectedUsers` *(each dimension scored `1–4`)*

| Priority | Composite Score Band | Impact (`0.45`) | Urgency (`0.35`) | AffectedUsers (`0.20`) | Typical Examples |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`P1` (Critical)** | `>= 3.30` | Complete work stoppage / security breach / outage | Immediate (`< 1 hr` SLA); hard deadline today | Entire org, site, department, or shared infra | Core VPN/DNS down for office; payroll/auth outage |
| **`P2` (High)** | `2.50 – 3.29` | Major degradation; workaround painful or missing | Same-day resolution needed (`< 4 hrs`) | Team or multiple users, or VIP/prod blocker | Shared ERP error blocking team; locked prod access |
| **`P3` (Medium)** | `1.70 – 2.49` | Single-user issue with partial workaround | Standard queue (`1–2 business days`) | Single user | Individual app bug; secondary permissions request |
| **`P4` (Low)** | `< 1.70` | Cosmetic, informational, or `NON_IT` administrative | No operational deadline / informational only | Single user or N/A (`NON_IT`) | Training notice, invoice routing, feature inquiry |

*Note: All `NON_IT` emails default to `P4` unless an explicit emergency facility/safety hazard states otherwise.*

---

## 3. Dual-Annotation Protocol (Zero-LLM Mandate)

1. **50-Email Pilot Calibration**: Both human annotators independently label the same 50 stratified emails first, then review disagreements together to align on boundary cases before touching the blind evaluation batch.
2. **Blind 20% Dual-Annotation Batch**:
   - **400 emails** labeled independently for `department` (`is_multi_issue`, `is_hard_negative` recorded).
   - **80 emails** labeled independently for `priority_level`.
   - **Blindness**: Exported CSVs strip any existing source tags or heuristic predictions; annotators must not share labels during the blind pass.
   - **Turnaround**: Target **7–10 days** for full dual annotation and adjudication.
3. **Agreement Gate & Strict Human-Only Rule**:
   - Target inter-annotator agreement: Cohen's $\kappa \ge 0.80$ (Department) and $\kappa \ge 0.70$ (Priority).
   - **NEVER use an LLM as the second annotator.** Both annotators must be human; disagreements after blind scoring are resolved in a documented adjudication pass.

---

## 4. Tie-Breaking Rules & Priority Edge Cases

1. **Exact Tie Between Two IT Departments:** Choose the **earliest failing technical layer** in the user journey: `IT_ACCESS` (authentication/identity) → `NETWORK` (connectivity/DNS/routing) → `APPLICATION` (post-login app logic/UI).
2. **Security Breach / Ransomware Override:** Any active credential theft, phishing compromise, ransomware, or unauthorized data exfiltration is ALWAYS **`P1`** regardless of user count, and requires escalation flag noting SOC hold.
3. **Maintenance / Tabletop Drill De-escalation:** Emails explicitly stating *"planned drill"*, *"tabletop exercise"*, or *"scheduled maintenance — not an outage"* are downgraded to **`P4`**.
4. **Keyword Stuffing Immunity:** Repeated urgency words (`"URGENT!!!"`) with no operational impact, outage, or affected-user scope remain **`P3`** or **`P4`**.
5. **Priority Boundary Tie-Breaker:** When two adjacent priority levels seem equally plausible and uncertainty involves potential service stoppage or multi-user impact, pick the **higher severity** tier (conservative SLA safety).

---

## 5. Annotator B Blind Template & Self-Validation Workflow

- **Blind Template Path:** `data/processed/dual_annotation/annotator_b_blind_template.csv`
- **Privacy Guarantee:** Subject and body fields are pre-masked via `core/pii_masker.py`, rows are keyed solely by deterministic `row_sha256_10`, and **zero** primary labels or model predictions are exposed.
- **Required Columns:** `row_sha256_10`, `masked_subject`, `masked_body`, `annotator_b_it_or_nonit` (`IT` | `NON_IT`), `annotator_b_department` (`IT_ACCESS` | `NETWORK` | `APPLICATION` | `NON_IT`), `annotator_b_priority` (`P1` | `P2` | `P3` | `P4`), `annotator_b_notes` (must remain PII-free).
- **Pre-Submission Validation CLI:**
  ```powershell
  .venv\Scripts\python.exe experiments/exp_e9_step92_dual_annotation_kappa.py --validate-annotator-b path\to\completed_annotator_b.csv
  ```
  Exits `0` only when row count, `row_sha256_10` order/alignment, label vocabularies, non-null completeness, and zero-PII notes checks all pass (exits `2` on any violation).

---

## 6. Formal Adjudication Procedure

1. Run `experiments/exp_e9_step92_dual_annotation_kappa.py --annotator-b path\to\completed_annotator_b.csv` to compute full Human-Human IAA (`Cohen's Kappa`, `QWK`, `PABAK`, `Gwet's AC1/AC2`, `Krippendorff's Alpha`, `Per-Class Kappa`, and `Bowker Symmetry`).
2. Review every row emitted to `results/tables/e9_step92_disagreements_masked.csv` in a joint Annotator A + Annotator B adjudication session (with a neutral third reviewer breaking any deadlock).
3. Record final consensus reasons without entering raw PII, and re-run Step 9.2 to archive final adjudicated agreement alongside the Model-vs-Human ceiling comparison.
