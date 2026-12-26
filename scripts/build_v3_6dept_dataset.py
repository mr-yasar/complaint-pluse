"""Build balanced 2,400-sample 6-department dataset + 60-sample cross-boundary adversarial set.

Outputs:
  - data/enterprise_6dept_v3.jsonl  (2,400 samples: 400 per department)
  - data/adversarial_eval_v3.jsonl  (60 samples: 10 hard-negative boundary tests per department)
Seed-locked (seed=42) for 100% deterministic reproducibility.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

SEED = 42
PER_DEPT = 400

DEPTS = ("IT_ACCESS", "NETWORK", "APPLICATION", "SECURITY", "PAYMENT", "NON_IT")

GREETINGS = (
    "Hi Team,",
    "Hello Support,",
    "Hi IT Helpdesk,",
    "Dear Team,",
    "Hey,",
    "Good morning,",
    "Good afternoon,",
    "",
)

CLOSINGS = (
    "Thanks,",
    "Regards,",
    "Please assist when possible.",
    "Thanks in advance!",
    "Best,",
    "Appreciate your quick help.",
    "",
)

TEAMS = (
    "Finance", "Sales", "Engineering", "Operations", "Procurement",
    "Customer Success", "Legal", "Analytics", "QA", "Marketing",
    "Supply Chain", "Support", "Product", "Accounting",
)

LOCATIONS = (
    "Hyderabad", "Pune", "Bengaluru", "Chennai", "Mumbai",
    "Noida", "US East", "London", "remote home office", "3rd floor bay B",
)

# Each department has diverse sub-intents: (subject_templates, body_templates, default_priority)
SUBTOPICS: dict[str, list[tuple[list[str], list[str], str]]] = {
    "IT_ACCESS": [
        (
            ["Okta MFA reset needed for new phone", "Authenticator codes not working after phone upgrade", "Locked out of 2FA token app"],
            [
                "I switched to a new phone and the Okta authenticator did not transfer. I cannot generate the 6-digit MFA code to sign in from {loc}.",
                "My 2FA push notifications stopped arriving on my mobile device. Please reset my MFA enrollment so the {team} team can continue work.",
                "Lost access to my authenticator app during travel. Asking for a temporary MFA bypass or fresh QR enrollment for my corporate login.",
            ],
            "P2",
        ),
        (
            ["Active Directory account locked out", "Windows domain password expired", "Cannot sign in to laptop after password change"],
            [
                "After entering the wrong password a few times, Active Directory locked my account. I am blocked from accessing my {team} tools in {loc}.",
                "My Windows domain password expired overnight and the self-service reset link fails to accept my new password.",
                "Unable to unlock my corporate workstation after changing my password this morning. Please unlock my AD account.",
            ],
            "P2",
        ),
        (
            ["SSO login failing with SAML assertion error", "Single sign-on invalid token on login screen", "OAuth redirect loop on corporate portal"],
            [
                "Trying to sign in through corporate SSO throws an invalid SAML assertion error. Other colleagues in {team} can sign in fine.",
                "Getting stuck in an OAuth redirect loop whenever I authenticate through Okta to open internal apps from {loc}.",
                "My SSO session keeps rejecting my federated identity claim. Need identity team to refresh my SAML group mapping.",
            ],
            "P2",
        ),
        (
            ["Requesting RBAC role access for {team} portal", "Need shared mailbox permission", "Grant read/write access to GitHub repo"],
            [
                "Please add my account to the {team} shared mailbox and grant viewer permissions to our Confluence workspace.",
                "New joiner in {team} needs standard RBAC role assignment and Jira project access before Friday onboarding.",
                "Could you grant me push access to the internal deployment repository and staging dashboard? Manager approval is attached.",
            ],
            "P3",
        ),
        (
            ["License provisioning for Adobe and Visio", "Requesting service account credentials rotation", "Laptop setup and admin rights request"],
            [
                "I need a corporate software license assigned to my user profile so I can open design files for {team}.",
                "Please rotate the expiring service account token for our {team} reporting connector and update vault permissions.",
                "Temporary local admin rights requested on my assigned laptop in {loc} to install the approved developer SDK.",
            ],
            "P3",
        ),
        (
            ["Entra ID group sync delayed for new hire", "Cannot access Google Workspace Drive folder", "Access revoked incorrectly after transfer"],
            [
                "Since transferring to {team}, my Azure Entra ID group permissions were removed and I can no longer open shared drives.",
                "My new hire account is missing calendar delegation and shared folder ACLs needed for daily meetings in {loc}.",
                "Please restore my standard access group membership after my internal role change took effect.",
            ],
            "P3",
        ),
    ],
    "NETWORK": [
        (
            ["Corporate VPN gateway not responding", "AnyConnect VPN disconnecting repeatedly", "Remote VPN outage blocking {team}"],
            [
                "Our remote workforce in {loc} cannot connect to the corporate VPN. AnyConnect hangs and displays gateway timeout error 800.",
                "IPSec VPN tunnel drops every three minutes while working remotely, disconnecting me from internal repositories and ticketing.",
                "All engineers in {loc} are failing VPN authentication right after the TLS handshake. Please check the VPN concentrator.",
            ],
            "P1",
        ),
        (
            ["Office Wi-Fi dropping on {loc}", "802.1X RADIUS authentication failing", "Slow corporate wireless connection"],
            [
                "The corporate Wi-Fi SSID keeps disconnecting every ten minutes in {loc}. Laptops fail 802.1X RADIUS authentication.",
                "Conference room wireless throughput dropped below 1 Mbps during our {team} call. Signal strength looks weak across the floor.",
                "Several colleagues in {loc} see 'Cannot connect to corporate Wi-Fi' after certificate renewal. Ethernet works temporarily.",
            ],
            "P2",
        ),
        (
            ["Firewall blocking outbound port 8443", "Need firewall whitelist for partner API", "TCP port 5432 timeout across VLAN"],
            [
                "Traffic from our {team} build server to the partner endpoint on port 8443 is being dropped by the perimeter firewall.",
                "Please inspect firewall NAT rules for our staging subnet in {loc}; outbound HTTPS connections time out immediately.",
                "Requesting a firewall allowlist change so our subnet can reach the approved vendor SFTP server on port 22.",
            ],
            "P3",
        ),
        (
            ["Internal DNS failing to resolve hostnames", "NXDOMAIN error for intranet domains", "DNS lookup timeout on office LAN"],
            [
                "Internal hostnames like git.nexora.internal and wiki.nexora.internal return NXDOMAIN from the DNS servers in {loc}.",
                "DNS resolution is taking 10+ seconds on the wired LAN, causing intermittent timeouts across {team} workstations.",
                "Primary corporate DNS resolver seems unreachable; switching temporarily restores lookup for external sites only.",
            ],
            "P2",
        ),
        (
            ["Network switch outage in {loc}", "Ethernet wall ports dead in bay", "Severe packet loss on WAN link"],
            [
                "All wired desktop jacks in {loc} lost link lights simultaneously, taking down the whole {team} floor.",
                "We are measuring 35% packet loss and huge latency spikes on the primary WAN circuit connecting {loc} to HQ.",
                "Traceroute stops at the core distribution switch after the maintenance window. Multiple rooms have zero internet access.",
            ],
            "P1",
        ),
        (
            ["Proxy PAC script blocking downloads", "SSL inspection cert error on proxy", "DHCP IP lease exhausted on guest network"],
            [
                "The corporate HTTP proxy is returning 407 authentication errors and dropping traffic for browsers in {loc}.",
                "Guest Wi-Fi clients cannot obtain a DHCP IP address this morning during the {team} workshop.",
                "Proxy SSL inspection is breaking package downloads with untrusted intermediate chain warnings.",
            ],
            "P3",
        ),
    ],
    "APPLICATION": [
        (
            ["ERP throwing HTTP 502 Bad Gateway", "Production CRM returning 503 unavailable", "Core web app outage for {team}"],
            [
                "The ERP portal is throwing HTTP 502 Bad Gateway and 503 Service Unavailable errors for {team} users in {loc}. Nobody can create work orders.",
                "Since 10:15 AM the internal CRM web application crashes on load with an unhandled 500 server exception.",
                "Our production dashboard returns gateway errors after the latest release deployment. Customers and staff are blocked.",
            ],
            "P1",
        ),
        (
            ["Oracle database error ORA-01017", "DB connection pool exhausted on order service", "SQL query timeout in analytics app"],
            [
                "The order processing microservice keeps logging database connection pool exhausted exceptions during peak {team} load.",
                "Nightly ETL batch failed with ORA-01017 invalid username/password after the database restart in {loc}.",
                "Running the monthly KPI report times out with a SQL deadlock error inside the reporting application.",
            ],
            "P2",
        ),
        (
            ["Outlook crashes opening Excel attachments", "Desktop client freezing after update", "Teams video call audio echoing bug"],
            [
                "Microsoft Outlook immediately closes itself whenever I double-click an Excel workbook attachment on my workstation.",
                "After yesterday's app update, the desktop client freezes with 'Not Responding' during normal {team} editing.",
                "PDF export inside our internal desktop tool renders blank pages since version 4.2 rolled out to {loc}.",
            ],
            "P3",
        ),
        (
            ["API deployment pipeline stuck in build", "CI/CD container pod crashing loop", "Webhook delivery retrying endlessly"],
            [
                "Our microservices Kubernetes pod is in CrashLoopBackOff right after merging the hotfix branch for {team}.",
                "The internal REST API returns malformed JSON schema errors on POST /orders since this morning's release.",
                "Scheduled webhook jobs are backing up in the message queue and throwing serialization exceptions.",
            ],
            "P2",
        ),
        (
            ["Dashboard CSV export button broken", "Search filter returning stale records", "UI pagination glitch in ticket portal"],
            [
                "Clicking Export to CSV in the analytics dashboard produces an empty 0-byte file for {team} managers.",
                "The inventory search bar ignores date range filters and always displays last week's cached records.",
                "Form validation rejects valid postal codes when submitting updates through the web portal in {loc}.",
            ],
            "P3",
        ),
        (
            ["Mobile app crashing on Android launch", "Browser blank screen after cache clear", "Plugin error inside Salesforce widget"],
            [
                "The internal field-service Android app force-closes on the splash screen immediately after sign-in in {loc}.",
                "Our CRM sidebar plugin throws JavaScript TypeError undefined when loading account history for {team}.",
                "Report scheduling wizard fails to save recurring weekly email jobs inside the BI web app.",
            ],
            "P3",
        ),
    ],
    "SECURITY": [
        (
            ["URGENT: Files encrypted with .lockd extension", "Ransomware note found on shared drive", "Suspected malware outbreak on laptop"],
            [
                "All documents on my desktop now end with .lockd and there is a text file READ_ME_TO_RECOVER demanding crypto payment. I unplugged the network cable.",
                "The mapped {team} shared drive started renaming files rapidly while I was working. Suspected ransomware infection in {loc}.",
                "Antivirus flagged a Trojan binary executing PowerShell scripts in the background and quarantined multiple system files.",
            ],
            "P1",
        ),
        (
            ["Suspicious login alert from foreign country", "Account takeover — emails sent I did not write", "Unauthorized MFA prompts received"],
            [
                "I received a security alert showing a successful login from a country I have never visited, and my Sent folder has outbound messages I did not write.",
                "Someone else is repeatedly triggering MFA push notifications on my phone at 2 AM while I am in {loc}.",
                "My corporate account appears compromised; clients reported strange emails asking them to wire funds to a new bank account.",
            ],
            "P1",
        ),
        (
            ["Phishing email asking for corporate credentials", "Suspicious link clicked by employee", "Spoofed executive wire transfer email"],
            [
                "I accidentally clicked a link in a convincing phishing email mimicking HR benefits and entered my corporate password.",
                "Multiple staff in {team} received a spoofed email claiming to be from the CEO demanding urgent gift card or wire transfers.",
                "Forwarding a suspicious attachment disguised as an urgent shipping notice with embedded macro warnings.",
            ],
            "P1",
        ),
        (
            ["Potential PII customer data leak", "Hardcoded API secret committed to repo", "Public bucket exposing internal records"],
            [
                "While reviewing logs for {team}, we discovered customer SSNs and phone numbers exposed without encryption in an external share link.",
                "A developer accidentally pushed a production AWS secret key and database password to a public Git repository.",
                "Found an unauthenticated S3 storage link serving internal employee payroll exports outside the corporate network.",
            ],
            "P1",
        ),
        (
            ["DLP alert triggered on massive USB copy", "Unauthorized remote desktop tool detected", "Suspicious outbound exfiltration traffic"],
            [
                "Endpoint DLP flagged 15 GB of confidential {team} spreadsheets being copied to an unencrypted personal USB drive in {loc}.",
                "Unknown remote administration software was installed without IT approval and is opening persistent outbound tunnels.",
                "SIEM alert triggered on repeated brute-force SSH scanning originating from a compromised host on the office subnet.",
            ],
            "P1",
        ),
        (
            ["Zero-day vulnerability CVE scan critical alert", "SSL certificate private key exposed", "Security incident escalation — tampered logs"],
            [
                "External researcher reported a critical remote code execution vulnerability affecting our public customer portal.",
                "TLS private key backup was found on a readable network share in {loc}; immediate revocation and reissuance required.",
                "Audit integrity check flagged unexpected deletion attempts on the production authentication log bucket.",
            ],
            "P1",
        ),
    ],
    "PAYMENT": [
        (
            ["December salary credit delayed", "Payroll batch stuck in processing", "Missing overtime pay in paycheck"],
            [
                "Several employees in {team} have not received their monthly salary credit yet. The payroll bank file appears stuck in processing.",
                "My payslip shows the wrong net salary amount and omits approved shift allowance for {loc}.",
                "Direct deposit payout failed with bank rejection code AC04 for three new hires this pay cycle.",
            ],
            "P1",
        ),
        (
            ["Payment gateway failed — HTTP 500 checkout", "Customer card transactions timing out", "Double charged credit card refund pending"],
            [
                "Live customer card transactions are failing at the payment gateway with HTTP 500 billing errors and declining legitimate orders.",
                "A customer was double charged on invoice settlement and their refund request has been pending for five business days.",
                "Stripe/UPI payment webhook callbacks stopped settling orders, leaving hundreds of checkout payments stuck in pending state.",
            ],
            "P1",
        ),
        (
            ["Vendor invoice mismatch on PO payout", "Duplicate supplier bill awaiting approval", "Accounts payable settlement rejected"],
            [
                "Our vendor invoice total does not match the approved purchase order line items, blocking accounts payable settlement.",
                "Supplier payment wire was returned due to an incorrect IBAN/IFSC routing field in the billing master record.",
                "Requesting urgent verification of vendor billing period overlap before we release the quarterly payout for {team}.",
            ],
            "P2",
        ),
        (
            ["Expense reimbursement overdue", "Corporate card statement reconciliation issue", "Travel allowance claim payout stuck"],
            [
                "My approved travel expense reimbursement from the {loc} client visit has been sitting in 'Pending Payout' for 21 days.",
                "Unable to reconcile three corporate credit card charges from the {team} offsite with our monthly billing ledger.",
                "Tax invoice PDF for my approved medical reimbursement shows duplicate GST deduction lines.",
            ],
            "P3",
        ),
        (
            ["Subscription billing auto-renewal error", "Customer chargeback dispute notice", "Credit note not applied to invoice"],
            [
                "Enterprise client received an auto-renewal invoice billing them twice for the same annual seat license.",
                "Accounts team received a bank chargeback notice for transaction TXN-88412 requiring settlement evidence.",
                "Approved credit note has not been deducted from the client's open receivable balance this billing cycle.",
            ],
            "P2",
        ),
        (
            ["TDS tax deduction certificate discrepancy", "ACH payout batch failed validation", "Billing webhook missing settlement ID"],
            [
                "Quarterly TDS withholding deduction on vendor invoice payouts does not match the agreed finance schedule.",
                "Automated ACH bank file upload failed schema validation during the {team} treasury payout window.",
                "Client payment receipt shows funds debited but the invoice ledger still marks the balance as unpaid.",
            ],
            "P2",
        ),
    ],
    "NON_IT": [
        (
            ["Casual leave request for next week", "Annual PTO dates approval", "Sick leave notification for {team}"],
            [
                "I would like to apply for two days of casual leave next Monday and Tuesday to attend a family wedding. A colleague will cover my shifts.",
                "Submitting my planned vacation PTO dates for next month. Please let me know if any HR leave form is required.",
                "Not feeling well today with a fever, so taking sick leave and will resume regular work from {loc} tomorrow.",
            ],
            "P4",
        ),
        (
            ["Broken office chair at desk", "Air conditioning AC too hot in {loc}", "Tube light flickering near bay"],
            [
                "The ergonomic chair at my workstation has a cracked armrest and broken height lever. Could Facilities replace it when convenient?",
                "The office air conditioning in {loc} has been blowing warm air all afternoon and the floor feels very stuffy.",
                "Two ceiling lights above the {team} conference table are flickering constantly and need maintenance replacement.",
            ],
            "P4",
        ),
        (
            ["Cafeteria lunch feedback and seating", "Office shuttle bus route timing", "Basement parking slot closed"],
            [
                "Could Facilities add more vegetarian lunch options in the cafeteria and refill the water dispenser near {loc}?",
                "Asking about the evening office transport shuttle departure timing from {loc} back toward the metro station.",
                "My assigned basement parking level was barricaded this morning for painting. Where should staff park today?",
            ],
            "P4",
        ),
        (
            ["Physical ID badge replacement request", "Desk relocation and monitor arm", "Stationery and whiteboard markers needed"],
            [
                "I misplaced my plastic building entry ID badge near the lobby and need HR/Admin security to issue a replacement card.",
                "Moving to a new seating bay in {loc} next Monday and requesting Facilities to move my pedestal drawer and footrest.",
                "Please restock dry-erase whiteboard markers, erasers, and printer paper trays in the {team} meeting room.",
            ],
            "P4",
        ),
        (
            ["HR experience letter request", "Employment verification letter needed", "Policy question about hybrid work days"],
            [
                "Could HR share an official employment verification letter on company letterhead for my residential lease application?",
                "Requesting clarity on the updated HR policy regarding optional holiday carry-forward and hybrid office attendance.",
                "Where can I download my signed offer letter and benefits handbook for medical insurance nomination?",
            ],
            "P4",
        ),
        (
            ["Conference room projector remote missing", "Restroom plumbing leak on {loc}", "Office plant and housekeeping cleanup"],
            [
                "There is a small water leak under the sink in the {loc} washroom near the pantry. Housekeeping should inspect soon.",
                "Please arrange deep cleaning for the {team} lounge carpet after yesterday's townhall snack event.",
                "Air purifier filter in the small huddle room smells dusty and probably needs a scheduled Facilities filter swap.",
            ],
            "P3",
        ),
    ],
}

# 60 cross-boundary hard-negative adversarial emails (10 per department)
ADVERSARIAL: list[tuple[str, str, str, str]] = [
    # IT_ACCESS (10) — mentions app/payroll/network/vpn/laptop keywords, yet root cause is identity/access!
    ("IT_ACCESS", "Cannot log into payroll portal due to locked AD account", "Every time I open the payroll site my Active Directory login says account locked out. My salary itself is fine; I just need an account unlock.", "P2"),
    ("IT_ACCESS", "Need Okta MFA reset to connect to VPN", "I replaced my phone so my 2FA token app stopped generating codes needed during VPN sign-in. The VPN gateway works for colleagues.", "P2"),
    ("IT_ACCESS", "ERP access denied — missing RBAC role", "The ERP dashboard loads fine with no 502 error, but it says '403 Forbidden: role FINANCE_VIEWER required'. Please grant my user role.", "P3"),
    ("IT_ACCESS", "SSO SAML error when opening HR leave portal", "I am not requesting leave today; corporate SSO throws invalid SAML assertion when trying to authenticate my identity into the HR site.", "P2"),
    ("IT_ACCESS", "Grant GitHub repo access for payment service", "I am onboarding to the billing engineering squad and need read/write permissions on the payment-api repository. No billing failure occurred.", "P3"),
    ("IT_ACCESS", "Shared mailbox permission for vendor invoices", "Please add me as a delegate to the accounts-payable shared mailbox so I can read incoming vendor bills. Not a payment dispute.", "P3"),
    ("IT_ACCESS", "Password expired blocking CRM login", "CRM is healthy and fast for my team, but my Windows domain password expired and self-service reset refuses my login.", "P2"),
    ("IT_ACCESS", "New hire license and Confluence access request", "Starting Monday in Facilities ops; please provision my corporate email account, Entra ID group, and Confluence seat.", "P3"),
    ("IT_ACCESS", "Revoke contractor SSO access after exit", "Routine offboarding: contractor contract ended Friday, please disable their Okta login and remove Slack/GitHub group membership.", "P3"),
    ("IT_ACCESS", "Local admin rights to install security scanner", "Not a security breach; I am a QA engineer needing temporary local admin permission to install the approved testing CLI tool.", "P3"),

    # NETWORK (10) — mentions ERP/SSO/payment/security keywords, yet root cause is network/DNS/WiFi/firewall/VPN!
    ("NETWORK", "ERP unreachable because corporate VPN dropped", "The ERP server is up for office staff, but remote engineers get VPN gateway timeout error 800 and cannot reach any internal host.", "P1"),
    ("NETWORK", "Firewall blocking payment gateway webhook port 8443", "Our payment app code is healthy; outbound packets to the payment processor on TCP port 8443 are dropped by the corporate firewall ACL.", "P2"),
    ("NETWORK", "Internal DNS returns NXDOMAIN for SSO host", "Okta SSO itself has no outage, but our office LAN DNS resolvers fail to resolve sso.nexora.internal and time out.", "P2"),
    ("NETWORK", "Wi-Fi drops during HR townhall stream", "On the 3rd floor bay B corporate Wi-Fi disconnects every 5 minutes due to 802.1X RADIUS auth drops. Facilities seating is fine.", "P2"),
    ("NETWORK", "Switch failure cut ethernet to Finance floor", "Finance team cannot process invoices solely because every wired Ethernet port on the 4th floor switch lost link lights.", "P1"),
    ("NETWORK", "High packet loss on WAN link to London office", "Users complain Teams and CRM are slow, and traceroute reveals 30% packet loss on the corporate MPLS WAN circuit.", "P2"),
    ("NETWORK", "Proxy returning 407 blocking security updates", "Not a malware alert; corporate HTTP proxy rejects outbound apt/pip updates with 407 proxy auth errors on our build subnet.", "P3"),
    ("NETWORK", "Need firewall whitelist for vendor SFTP port 22", "Procurement needs outbound network route and NAT allowlist to reach the supplier SFTP IP on port 22.", "P3"),
    ("NETWORK", "Guest Wi-Fi DHCP pool exhausted", "Visitors attending the office workshop cannot obtain an IP address from the guest wireless DHCP server.", "P3"),
    ("NETWORK", "VPN split tunnel dropping internal git traffic", "After connecting to AnyConnect VPN, routing table fails to push internal CIDR subnets so git and Jira hang.", "P2"),

    # APPLICATION (10) — mentions payment/SSO/VPN/HR/leave keywords, yet root cause is software bug/502/DB/crash!
    ("APPLICATION", "Payroll web app throwing HTTP 502 Bad Gateway", "The payroll application server returns HTTP 502 Bad Gateway when anyone clicks Generate Slip. Salary funds and bank files have not failed.", "P1"),
    ("APPLICATION", "Leave approval button broken in HR portal", "Not asking for leave; the Submit button inside the HR web application throws a JavaScript TypeError and never saves the form.", "P3"),
    ("APPLICATION", "CRM database connection pool exhausted", "Our cloud CRM service logs 'connection pool exhausted' and HTTP 503 timeouts under load. Office Wi-Fi and VPN are completely normal.", "P1"),
    ("APPLICATION", "Outlook desktop crashes opening PDF invoice", "Not a billing discrepancy; Microsoft Outlook force-closes with a memory exception every time I preview any PDF attachment.", "P3"),
    ("APPLICATION", "ORA-01017 database error in reporting ETL", "The nightly business intelligence ETL job fails with Oracle ORA-01017 database exception after the DB container restarted.", "P2"),
    ("APPLICATION", "Security audit dashboard CSV export empty", "No security breach or leak; the CSV Export feature inside our compliance dashboard app downloads a 0-byte broken file.", "P3"),
    ("APPLICATION", "Kubernetes pod CrashLoopBackOff after deploy", "The billing UI microservice keeps restarting in CrashLoopBackOff right after today's CI/CD deployment roll-out.", "P2"),
    ("APPLICATION", "Search bar showing stale tickets in web portal", "The application frontend cache ignores date filters and displays yesterday's records even after refreshing the browser.", "P3"),
    ("APPLICATION", "Mobile app freezes on launch after Android update", "The internal field-service Android app hangs on the splash screen with an unhandled NullPointerException.", "P3"),
    ("APPLICATION", "API returning malformed JSON on POST /orders", "Internal REST service returns HTTP 500 JSON serialization error for orders with decimal quantities.", "P2"),

    # SECURITY (10) — mentions invoice/HR/MFA/VPN/file keywords, yet root cause is malicious threat/breach/phishing/ransomware!
    ("SECURITY", "Invoice email sent from my account — I was hacked", "My Sent folder contains outbound fake invoice emails asking clients to wire money to a new bank account. I did not write them.", "P1"),
    ("SECURITY", "Desktop files locked with .lockd crypto note", "My Excel payroll sheets now end in .lockd with a READ_ME_TO_RECOVER ransom demand asking for crypto payment on the shared drive.", "P1"),
    ("SECURITY", "Phishing link disguised as HR leave policy", "I clicked a spoofed HR leave policy email and typed my corporate password into a fake login page. Please investigate immediately.", "P1"),
    ("SECURITY", "Unauthorized MFA prompts from unknown country", "Someone else is logging into my account from a foreign country I have never visited and spamming MFA approvals on my phone.", "P1"),
    ("SECURITY", "Public link leaking customer PII database dump", "Found an externally exposed storage URL containing unencrypted customer phone numbers, emails, and SSNs.", "P1"),
    ("SECURITY", "Hardcoded production key leaked in public GitHub", "A contractor accidentally committed our live payment gateway secret API key to a public GitHub repository.", "P1"),
    ("SECURITY", "Malware trojan running hidden PowerShell script", "Endpoint antivirus detected an unknown trojan binary attempting privilege escalation and outbound command-and-control traffic.", "P1"),
    ("SECURITY", "Suspicious USB mass-copy DLP breach alert", "DLP triggered after 20 GB of confidential source code and customer lists were copied to an unauthorized personal USB drive.", "P1"),
    ("SECURITY", "Spoofed CEO wire transfer fraud request", "Finance received an urgent spoofed email posing as the CEO instructing immediate confidential wire transfer to an external bank.", "P1"),
    ("SECURITY", "Tampered authentication logs deletion attempt", "SIEM detected an unauthorized actor trying to wipe SSO audit trails and escalate privileges on the domain controller.", "P1"),

    # PAYMENT (10) — mentions portal/app/email/HR/VPN keywords, yet root cause is payroll/invoice/refund/billing/checkout!
    ("PAYMENT", "December salary credit still missing from bank", "HR portal opens fine, no login issues — my actual December salary direct deposit has not arrived in my bank account yet.", "P1"),
    ("PAYMENT", "Customer double charged during card checkout", "The app UI works, but Stripe billed the customer credit card twice for invoice #4491 and the refund is stuck pending.", "P1"),
    ("PAYMENT", "Vendor invoice total mismatches approved PO", "Accounts payable cannot release payout because the supplier billed an extra tax line item not listed on the purchase order.", "P2"),
    ("PAYMENT", "Travel expense reimbursement overdue by 3 weeks", "Manager approved my flight expense claim weeks ago, yet the finance reimbursement payout has still not hit my bank.", "P3"),
    ("PAYMENT", "Payment gateway HTTP 500 rejecting cards", "All live checkout transactions are failing at the payment processor with gateway declines and missing settlement IDs.", "P1"),
    ("PAYMENT", "Duplicate auto-renewal billing sent to client", "Enterprise client was billed twice on their annual SaaS subscription invoice and requested an immediate credit note.", "P2"),
    ("PAYMENT", "ACH payroll bank file rejected with error code", "Treasury uploaded this month's salary payout batch and the bank rejected the ACH file due to an invalid routing number.", "P1"),
    ("PAYMENT", "Bank chargeback dispute on transaction TXN-7731", "We received an official card chargeback notice from the acquiring bank requiring invoice settlement documentation.", "P2"),
    ("PAYMENT", "Incorrect TDS tax deduction on supplier payout", "Withholding tax calculated on vendor payout #9012 does not match our agreed finance compliance rate.", "P2"),
    ("PAYMENT", "Payslip omits approved overtime allowance", "Checked my downloaded payslip and the approved night-shift allowance payout is missing from the net salary amount.", "P2"),

    # NON_IT (10) — mentions monitor/laptop/security/badge/finance keywords, yet root cause is HR/Facilities/Admin!
    ("NON_IT", "Broken chair right next to my big monitor", "The monitor works perfectly; my office chair armrest snapped and the height lever broke at seat 2A-09. Facilities swap please.", "P4"),
    ("NON_IT", "Air conditioning freezing cold on Finance floor", "Finance team is wearing jackets because the office AC vent above bay 4C is stuck on maximum cooling. No IT issue.", "P4"),
    ("NON_IT", "Casual leave dates for cousin wedding", "Applying for casual leave Monday and Tuesday next week; no VPN or laptop access needed while travelling.", "P4"),
    ("NON_IT", "Lost plastic physical building ID badge", "I dropped my physical swipe ID card near the cafeteria lobby. Please issue a new plastic entry badge; my Okta login works.", "P4"),
    ("NON_IT", "Need employment verification letter from HR", "Requesting an HR experience and employment letter on company letterhead for my apartment rental agreement.", "P4"),
    ("NON_IT", "Cafeteria lunch vendor hygiene feedback", "The vegetarian lunch counter ran out early and the water cooler near the server room corridor needs refilling.", "P4"),
    ("NON_IT", "Basement parking slot barricaded today", "Could Admin clarify where employees should park their bikes and cars while basement level B1 painting is underway?", "P4"),
    ("NON_IT", "Evening office shuttle bus arrived late", "Transport desk: the 6:30 PM company cab shuttle from Pune campus skipped the east gate pickup point.", "P4"),
    ("NON_IT", "Flickering washroom light and minor sink leak", "The light tube in the 2nd floor restroom flickers and the washbasin tap drips steadily. Housekeeping maintenance needed.", "P4"),
    ("NON_IT", "Conference room whiteboard markers empty", "Please restock whiteboard markers, erasers, and sticky notes inside huddle room 3A before tomorrow's planning meeting.", "P4"),
]


def main() -> None:
    rng = random.Random(SEED)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    idx = 1
    for dept in DEPTS:
        topics = SUBTOPICS[dept]
        for i in range(PER_DEPT):
            subjs, bodies, base_prio = topics[i % len(topics)]
            team = rng.choice(TEAMS)
            loc = rng.choice(LOCATIONS)
            greet = rng.choice(GREETINGS)
            close = rng.choice(CLOSINGS)
            s_tpl = rng.choice(subjs)
            b_tpl = rng.choice(bodies)

            # Add realistic phrasing variation
            subj = s_tpl.format(team=team, loc=loc)
            body_core = b_tpl.format(team=team, loc=loc)
            if rng.random() < 0.25:
                subj = f"RE: {subj}"
            if rng.random() < 0.30:
                body_core = f"{body_core} Ticket context: {team} team operating from {loc}."
            if rng.random() < 0.20:
                body_core = f"{body_core} Please update us as soon as someone picks this up."
            if rng.random() < 0.12:
                # Realistic slight urgency negation trap
                body_core = f"{body_core} (Update: not a company-wide blocker, just flagging for tracking.)"
                prio = "P4" if dept == "NON_IT" else "P3"
            else:
                prio = base_prio

            # Occasional realistic benign PII markers (already sanitized-style synthetic tokens)
            if rng.random() < 0.15:
                body_core += f" Contact ext {rng.randint(1000, 9999)} or EMP-{rng.randint(10000, 99999)}."

            parts = [p for p in (greet, body_core, close) if p]
            full_body = "\n\n".join(parts)

            rows.append(
                {
                    "id": f"v3_{idx:04d}",
                    "subject": subj,
                    "body": full_body,
                    "department": dept,
                    "priority": prio,
                    "split": "train",
                    "source": "enterprise_6dept_v3",
                }
            )
            idx += 1

    rng.shuffle(rows)
    out_main = DATA_DIR / "enterprise_6dept_v3.jsonl"
    with out_main.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    adv_rows = []
    for i, (dept, subj, body, prio) in enumerate(ADVERSARIAL, start=1):
        adv_rows.append(
            {
                "id": f"adv3_{i:03d}",
                "subject": subj,
                "body": body,
                "department": dept,
                "priority": prio,
                "split": "adversarial_eval",
                "source": "adversarial_boundary_v3",
            }
        )
    out_adv = DATA_DIR / "adversarial_eval_v3.jsonl"
    with out_adv.open("w", encoding="utf-8") as f:
        for r in adv_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Wrote {len(rows)} samples to {out_main}")
    print(f"Wrote {len(adv_rows)} adversarial boundary samples to {out_adv}")
    counts = {d: sum(1 for r in rows if r["department"] == d) for d in DEPTS}
    print("Department distribution:", counts)


if __name__ == "__main__":
    main()
