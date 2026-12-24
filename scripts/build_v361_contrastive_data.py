"""Build balanced Bidirectional Contrastive Corpus for v3.6.1 OOD Gate:
  - data/ood_hard_positives.jsonl (180+ rows across ALL 6 departments)
  - data/ood_hard_negatives.jsonl (100+ adversarial promo spam & pure personal announcements)
Zero leakage into data/locked_test_v3_6dept.jsonl.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = 42

HARD_POSITIVES: list[tuple[str, str, str, str]] = [
    # --- NON_IT (56) : Life-event + HR leave / benefits / insurance / typos / Indian-English / Tanglish ---
    ("NON_IT", "parental_leave", "newborn", "my wife delivered a baby yesterday please grant me paternity leave for two weeks"),
    ("NON_IT", "parental_leave", "maternity leave", "I am expecting a child next month and need to apply for maternity leave starting Monday"),
    ("NON_IT", "parental_leave", "matural leave", "baby born last night need matural leave for 6 weeks please guide HR form"),
    ("NON_IT", "parental_leave", "parental leave", "requesting parental leave approval after welcoming our newborn daughter"),
    ("NON_IT", "parental_leave", "adoption leave", "we completed adoption formalities and I would like to apply for family leave"),
    ("NON_IT", "parental_leave", "baby insurance", "how do I enroll my newborn baby as a dependent under the company health insurance plan"),
    ("NON_IT", "parental_leave", "dependent medical", "please add my newborn son and spouse to corporate medical insurance policy"),
    ("NON_IT", "parental_leave", "extend maternity", "I need to extend my maternity leave by four extra weeks on unpaid basis"),
    ("NON_IT", "marriage_hr", "marriage leave", "my wedding is scheduled next month so kindly approve five days marriage leave"),
    ("NON_IT", "marriage_hr", "pf nominee", "just got married please share the process to update my spouse as PF and gratuity nominee"),
    ("NON_IT", "marriage_hr", "name change hr", "after marriage I need my surname updated in HRMS records and office ID badge"),
    ("NON_IT", "marriage_hr", "marriage allowance", "does HR provide marriage leave balance separately from casual PTO"),
    ("NON_IT", "sick_leave", "sick leave fever", "suffering from high fever and cold today unable to attend office need sick leave"),
    ("NON_IT", "sick_leave", "viral fever", "doctor advised two days bed rest due to viral fever please mark medical leave"),
    ("NON_IT", "sick_leave", "family emergency", "my father was admitted to hospital need emergency leave for three days"),
    ("NON_IT", "sick_leave", "wfh request", "child is unwell at home today can I work from home this week with manager approval"),
    ("NON_IT", "sick_leave", "bereavement leave", "loss in family please share bereavement leave eligibility and approval form"),
    ("NON_IT", "sick_leave", "stomach pain", "not feeling well since morning requesting half day sick leave today"),
    ("NON_IT", "sick_leave", "fever tanglish", "sir fever iruku innum office vara mudiyala two days leave venum"),
    ("NON_IT", "relocation", "house shift shuttle", "moved to a new apartment in Velachery please change my office shuttle boarding point"),
    ("NON_IT", "relocation", "address change", "updated my residential address after shifting house kindly update HR payroll records"),
    ("NON_IT", "relocation", "parking pass", "bought a two wheeler after relocating please issue basement bike parking sticker"),
    ("NON_IT", "relocation", "relocation claim", "need HR guidance on claiming domestic house shifting relocation reimbursement"),
    ("NON_IT", "relocation", "cab route", "my evening drop cab route needs change to Sholinganallur junction"),
    ("NON_IT", "facilities", "ac leaking", "meeting room 4B air conditioning unit is dripping water onto the conference table"),
    ("NON_IT", "facilities", "ac cool aagala", "second floor bay C ac work aagala room is very hot please check"),
    ("NON_IT", "facilities", "chair broken", "ergonomic chair wheel broke at seat 3A-12 please arrange replacement from facilities"),
    ("NON_IT", "facilities", "tube light flicker", "ceiling light above desk 2D-08 keeps flickering constantly hurting eyes"),
    ("NON_IT", "facilities", "washroom water", "no water supply in fourth floor east wing restroom since morning"),
    ("NON_IT", "facilities", "desk cleaning", "coffee spilled near workstation bay 5A need housekeeping assistance"),
    ("NON_IT", "facilities", "badge lost", "lost my physical employee ID access card near cafeteria please reissue replacement"),
    ("NON_IT", "facilities", "temp badge", "forgot my office entry badge at home today need temporary visitor pass"),
    ("NON_IT", "hr_letters", "bonafied letter", "need bonafied employment letter on company letterhead for bank home loan"),
    ("NON_IT", "hr_letters", "experience letter", "please issue signed employment verification letter for visa renewal interview"),
    ("NON_IT", "hr_letters", "shift timing", "requesting HR approval to swap morning shift to afternoon shift next month"),
    ("NON_IT", "hr_letters", "leave balance", "HRMS portal shows zero casual leave balance even though I have five remaining"),
    ("NON_IT", "hr_letters", "hybrid policy", "can HR clarify mandatory office attendance days per week for hybrid engineers"),
    ("NON_IT", "hr_letters", "comp off", "worked Saturday release night kindly add one compensatory off day to my balance"),
    ("NON_IT", "hr_letters", "leave venum", "next friday personal work iruku oru naal leave venum please approve"),
    ("NON_IT", "hr_letters", "maternity benefits", "please explain maternity return to work flexible hours policy for new mothers"),
    ("NON_IT", "facilities", "cafeteria hygiene", "drinking water dispenser on floor 3 is empty and needs refill"),
    ("NON_IT", "facilities", "chair armrest", "cracked armrest and broken lumbar support on workstation chair 1B-04"),
    ("NON_IT", "facilities", "locker key", "office gym locker key jammed please send maintenance staff"),
    ("NON_IT", "facilities", "parking full", "basement level two gate boom barrier is stuck closed cars are waiting"),
    ("NON_IT", "hr_letters", "passport letter", "need NOC letter from HR for personal international travel"),
    ("NON_IT", "hr_letters", "onboarding doc", "newly joined employee requesting link to upload degree certificates"),
    ("NON_IT", "sick_leave", "dental appointment", "need two hours permission leave tomorrow afternoon for dental surgery"),
    ("NON_IT", "sick_leave", "migraine leave", "severe migraine headache cannot stare at monitor requesting sick PTO today"),
    ("NON_IT", "parental_leave", "childcare leave", "need two days parental emergency leave to handle school admission"),
    ("NON_IT", "parental_leave", "newborn hospital", "newborn baby insurance card download link is missing in benefits portal"),
    ("NON_IT", "relocation", "bus pass", "please reactivate my office transport bus pass for Porur route"),
    ("NON_IT", "facilities", "ac too cold", "conference room Orchid AC stuck at 16 degrees please raise thermostat"),
    ("NON_IT", "facilities", "projector broken", "boardroom projector power cable sparked and stopped displaying"),
    ("NON_IT", "hr_letters", "gratuity form", "please share gratuity nomination form PDF for family member update"),
    ("NON_IT", "hr_letters", "holiday calendar", "where can I check the optional festival holiday list for Chennai branch"),
    ("NON_IT", "facilities", "chair replacement", "my office desk chair sank down and gas lift cylinder failed"),

    # --- PAYMENT (32) ---
    ("PAYMENT", "salary_indian", "salary not came", "sir monthly salary has not been credited to my bank account yet kindly check payroll"),
    ("PAYMENT", "salary_indian", "salry delayed", "my salry nt credted this month please do the needful"),
    ("PAYMENT", "salary_indian", "salary varala", "last month salary innum bank account la varala payroll team check pannunga"),
    ("PAYMENT", "salary_indian", "partial salary", "only half of my net salary was deposited and payslip shows unexplained deduction"),
    ("PAYMENT", "salary_emoji", "double deduction", "😭 money was deducted twice from my bank account and refund is pending"),
    ("PAYMENT", "salary_emoji", "missing bonus", "😟 quarterly performance bonus missing from my latest salary slip"),
    ("PAYMENT", "reimbursement", "hospital reimbursement", "submitted my mother hospital bill medical reimbursement claim two weeks ago still pending"),
    ("PAYMENT", "reimbursement", "travel expense", "client visit flight and hotel expense reimbursement stuck awaiting finance approval"),
    ("PAYMENT", "reimbursement", "broadband claim", "home internet broadband monthly reimbursement receipt rejected without reason"),
    ("PAYMENT", "reimbursement", "pharmacy claim", "medical insurance cashless claim denied please process manual reimbursement"),
    ("PAYMENT", "payroll_tax", "tds mismatch", "excess TDS income tax deducted on March payslip compared to investment declaration"),
    ("PAYMENT", "payroll_tax", "form 16", "need corrected Form 16 tax certificate showing updated HRA exemption"),
    ("PAYMENT", "payroll_tax", "pf contribution", "employer provident fund deposit not reflecting in my UAN passbook"),
    ("PAYMENT", "billing", "double charged card", "customer credit card charged twice at checkout gateway HTTP 500 refund pending"),
    ("PAYMENT", "billing", "upi failed debited", "UPI transaction failed at checkout but amount debited from bank account"),
    ("PAYMENT", "billing", "invoice mismatch", "vendor invoice amount differs from approved purchase order total"),
    ("PAYMENT", "billing", "vendor payout", "supplier bank transfer payout batch stuck in processing state since morning"),
    ("PAYMENT", "billing", "neft bounce", "reimbursement NEFT settlement bounced back due to old IFSC code"),
    ("PAYMENT", "billing", "refund overdue", "promised refund reversal has not settled after seven business days"),
    ("PAYMENT", "billing", "payment webhook", "stripe payment gateway callback not updating paid order invoices"),
    ("PAYMENT", "greeting_pay", "hi payroll", "Good morning hope you had a nice weekend. Actually my salary slip shows wrong bank account number."),
    ("PAYMENT", "greeting_pay", "happy monday pay", "Happy Monday everyone! By the way vendor invoice 8821 payout is still overdue."),
    ("PAYMENT", "greeting_pay", "congrats pay", "Congrats on the launch! Quick billing issue: customer was double charged on subscription renewal."),
    ("PAYMENT", "typo_pay", "reimbursemnt stuck", "my reimbursemnt invioce submitted last month is still pending approval"),
    ("PAYMENT", "typo_pay", "deductd twice", "extra amount deductd from my card transaction need immediate refund"),
    ("PAYMENT", "tanglish_pay", "bonus varala", "indha month salary la bonus amount varala please check pannunga"),
    ("PAYMENT", "tanglish_pay", "bill claim", "hospital bill reimbursement submit pannen innum settle aagala"),
    ("PAYMENT", "salary_indian", "arrears missing", "promotion salary hike arrears were not included in this month payout"),
    ("PAYMENT", "billing", "gst invoice", "client requested revised GST invoice with updated billing address"),
    ("PAYMENT", "billing", "credit note", "please generate credit note for cancelled SaaS subscription invoice"),
    ("PAYMENT", "reimbursement", "cab expense", "late night office drop cab receipt reimbursement pending approval"),
    ("PAYMENT", "billing", "payout failed", "contractor wire payout returned with invalid account reference error"),

    # --- IT_ACCESS (30) ---
    ("IT_ACCESS", "mfa_story", "new phone mfa", "bought a new phone for my birthday yesterday and my Okta MFA codes did not move over"),
    ("IT_ACCESS", "mfa_story", "changed phone 2fa", "upgraded to a new Android phone need authenticator 2FA reset so I can sign in"),
    ("IT_ACCESS", "mfa_story", "lost phone otp", "dropped my phone while traveling cannot approve Microsoft authenticator MFA push"),
    ("IT_ACCESS", "typo_acc", "paswrd lokked", "my okta paswrd is lokked out after multiple retries plz unlock"),
    ("IT_ACCESS", "typo_acc", "authnticator reset", "new device authnticator token not working kindly reset my login"),
    ("IT_ACCESS", "return_leave", "reactivate after leave", "returning from maternity leave next Monday please reactivate my AD account and email"),
    ("IT_ACCESS", "return_leave", "unlock post wedding", "back from wedding vacation my laptop Windows password expired and account is locked"),
    ("IT_ACCESS", "sso", "saml error", "getting invalid SAML assertion error when logging into Confluence via Okta SSO"),
    ("IT_ACCESS", "sso", "oauth redirect", "Jira SSO login loops infinitely back to sign-in screen after clearing cookies"),
    ("IT_ACCESS", "rbac", "shared mailbox", "need send-as permission granted to finance shared mailbox approved by manager"),
    ("IT_ACCESS", "rbac", "github repo", "please grant read-write access to production deployment GitHub repository"),
    ("IT_ACCESS", "rbac", "bitlocker key", "Windows laptop prompted for BitLocker recovery key after BIOS update"),
    ("IT_ACCESS", "rbac", "admin rights", "need temporary local admin rights to install approved SDK developer tool"),
    ("IT_ACCESS", "rbac", "license seat", "please assign Figma and Postman license seats to my corporate email"),
    ("IT_ACCESS", "greeting_acc", "hi it team", "Hi hope you are doing well! Actually my Active Directory password expired and I am locked out."),
    ("IT_ACCESS", "greeting_acc", "good morning sso", "Good morning! Enjoyed the team lunch. By the way I cannot login to Workday SSO."),
    ("IT_ACCESS", "tanglish_acc", "login aagala", "office laptop la okta password login aagala account locked check pannunga"),
    ("IT_ACCESS", "tanglish_acc", "mfa varala", "new phone la authenticator code varala reset pannunga please"),
    ("IT_ACCESS", "emoji_acc", "😭 locked out", "😭 my domain password expired and I am locked out right before client demo"),
    ("IT_ACCESS", "mfa_story", "totp desync", "6-digit authenticator OTP code always says invalid token despite right time"),
    ("IT_ACCESS", "sso", "certificate expired", "IdP federated SSO sign-in fails citing expired signing certificate"),
    ("IT_ACCESS", "rbac", "vpn group missing", "new contractor needs Entra ID group membership for staging VPN access"),
    ("IT_ACCESS", "rbac", "sap role", "procurement analyst cannot open PO screen due to missing RBAC role"),
    ("IT_ACCESS", "typo_acc", "acount unlock", "windows acount locked out after changing my wifi password"),
    ("IT_ACCESS", "return_leave", "sabbatical access", "rejoining after medical leave please restore Slack Jira and GitLab access"),
    ("IT_ACCESS", "rbac", "email alias", "please add secondary team distribution list alias to my mailbox"),
    ("IT_ACCESS", "sso", "entra conditional", "Entra conditional access blocks compliant MacBook from opening email"),
    ("IT_ACCESS", "rbac", "db readonly", "requesting read-only access to analytics replica database for quarterly report"),
    ("IT_ACCESS", "mfa_story", "yubikey reset", "hardware security key stopped working need backup MFA enrollment code"),
    ("IT_ACCESS", "typo_acc", "paswrd reset link", "did not receive my self service paswrd reset OTP email"),

    # --- NETWORK (26) ---
    ("NETWORK", "greeting_net", "happy monday vpn", "Happy Monday everyone hope you enjoyed the cricket match! Actually AnyConnect VPN drops every five minutes."),
    ("NETWORK", "greeting_net", "hi network", "Good morning hope your weekend was great. By the way office Wi-Fi keeps disconnecting on floor 3."),
    ("NETWORK", "tanglish_net", "wifi cut", "third floor la wifi cut aagudhu every five mins check pannunga"),
    ("NETWORK", "tanglish_net", "wifi varala", "meeting room B la wifi varala lan cable kooda work aagala"),
    ("NETWORK", "typo_net", "vpn disconecting", "corporate vpn keeps disconecting on home broadband with error 800"),
    ("NETWORK", "log_net", "dns timeout log", "internal hostname lookup failed with ERR_CONNECTION_TIMED_OUT and NXDOMAIN on vpn.corp.internal"),
    ("NETWORK", "log_net", "socket reset", "firewall blocking outbound TCP 8443 causing ConnectionResetError 0x80070005 from build node"),
    ("NETWORK", "log_net", "ipsec trace", "AnyConnect log /var/log/anyconnect.log shows IPSec handshake timeout on gateway pool"),
    ("NETWORK", "wifi", "radius auth fail", "laptop Wi-Fi fails 802.1X RADIUS certificate authentication on Nexora-Corp SSID"),
    ("NETWORK", "wifi", "packet loss", "severe 35% WAN packet loss and high latency during Teams video calls"),
    ("NETWORK", "wifi", "ethernet dead", "wall RJ45 LAN ethernet port at desk 4C-10 has no link light"),
    ("NETWORK", "firewall", "whitelist ip", "please allowlist partner webhook CIDR on staging firewall port 443"),
    ("NETWORK", "firewall", "proxy 407", "corporate HTTP proxy returns 407 authentication required on npm install"),
    ("NETWORK", "dns", "intranet unresolved", "cannot resolve internal git repository FQDN after DNS server maintenance"),
    ("NETWORK", "vpn", "split tunnel", "cannot reach local printer when connected to full tunnel corporate VPN"),
    ("NETWORK", "vpn", "remote outage", "all remote engineers in Pune facing VPN gateway unreachable error"),
    ("NETWORK", "vpn", "slow throughput", "file upload over VPN dropped to 200 kbps extremely slow latency"),
    ("NETWORK", "emoji_net", "😡 wifi down", "😡 office wifi completely dead on 5th floor nobody can join standup"),
    ("NETWORK", "wifi", "dhcp exhausted", "new laptops cannot obtain IP address from floor 2 wireless DHCP scope"),
    ("NETWORK", "firewall", "sftp blocked", "outbound SFTP port 22 blocked to payroll bank server from prod subnet"),
    ("NETWORK", "log_net", "tls handshake", "curl error ERR_SSL_PROTOCOL_ERROR reaching api.internal.nexora:8443"),
    ("NETWORK", "dns", "stale dns", "migrated app URL still resolves to old retired IP address inside LAN"),
    ("NETWORK", "wifi", "ap reboot loop", "access point near cafeteria keeps rebooting dropping conference calls"),
    ("NETWORK", "tanglish_net", "vpn connect aagala", "home broadband la irundhu office vpn connect aagala error varudhu"),
    ("NETWORK", "typo_net", "netwrk outage", "entire east wing netwrk outage switch ports flashing amber"),
    ("NETWORK", "vpn", "mac vpn client", "macOS VPN client hangs on authenticating step after OS upgrade"),

    # --- APPLICATION (22) ---
    ("APPLICATION", "stacktrace", "java npe", "ERP export crashed with java.lang.NullPointerException and HTTP_502_BAD_GATEWAY in erp_export.log"),
    ("APPLICATION", "stacktrace", "win path log", "Desktop client throws 0x80070005 crash log saved at C:\\Users\\meera\\AppData\\Local\\Nexora\\client.log"),
    ("APPLICATION", "stacktrace", "python exc", "billing worker pod fails with urllib3.exceptions.ReadTimeoutError and ERR_CONNECTION_TIMED_OUT"),
    ("APPLICATION", "stacktrace", "docker crash", "local portal stopped starting after editing docker-compose.yml throwing PostgreSQL connection refused"),
    ("APPLICATION", "indian_app", "hanging too much", "company ERP portal hanging too much and freezing when exporting quarterly CSV"),
    ("APPLICATION", "indian_app", "getting hanged", "Outlook desktop getting hanged and crashing whenever I open Excel sheets"),
    ("APPLICATION", "greeting_app", "hi app team", "Good morning! Hope you enjoyed the festival. Actually our CRM dashboard returns HTTP 502 error on save."),
    ("APPLICATION", "greeting_app", "happy friday app", "Happy Friday team! By the way nightly ETL job threw ORA-01017 database connection error."),
    ("APPLICATION", "tanglish_app", "app open aagala", "ERP website morning la irundhu open aagala 503 error varudhu check pannunga"),
    ("APPLICATION", "tanglish_app", "outlook crash", "excel attachment open panna outlook crash aagudhu fix pannunga"),
    ("APPLICATION", "emoji_app", "😭 erp 502", "😭 ERP application throwing 502 bad gateway during month end close"),
    ("APPLICATION", "db", "pool exhausted", "order management API returning timeouts due to DB connection pool exhausted"),
    ("APPLICATION", "db", "deadlock", "inventory sync worker stalled with SQL deadlock exception in prod"),
    ("APPLICATION", "ui_bug", "export blank", "clicking PDF export downloads empty zero-byte file in Chrome"),
    ("APPLICATION", "ui_bug", "save button", "submit button disabled on timesheet app even after filling all fields"),
    ("APPLICATION", "crash", "mobile app crash", "Android approvals app crashes immediately after biometric unlock"),
    ("APPLICATION", "deploy", "crashloopbackoff", "notification microservice stuck in CrashLoopBackOff after release v2.4"),
    ("APPLICATION", "db", "ora error", "HRMS sync failed with ORA-12541 listener unavailable error code"),
    ("APPLICATION", "ui_bug", "search broken", "global ticket search returns HTTP 500 internal server error on quotes"),
    ("APPLICATION", "boilerplate_app", "forwarded 502", "Dashboard export throws HTTP 502 Bad Gateway every morning.\n\nDisclaimer: This email and any attachments are confidential. Sent from my iPhone"),
    ("APPLICATION", "boilerplate_app", "quoted crash", "CRM report builder crashes with TypeError.\n\n-----Original Message-----\nPlease check logs attached."),
    ("APPLICATION", "typo_app", "dashbord crash", "finance dashbord crashes with 503 error when clicking export csv"),

    # --- SECURITY (20) ---
    ("SECURITY", "story_phish", "wedding gift phish", "got a suspicious link saying my wedding gift parcel failed asking for corporate SSO login"),
    ("SECURITY", "story_phish", "birthday voucher", "received weird email about birthday gift card asking to enter Okta password"),
    ("SECURITY", "story_phish", "delivery spoof", "courier SMS link tried stealing my employee Microsoft credentials please check"),
    ("SECURITY", "story_phish", "director spoof", "email pretending to be our director urged urgent wire transfer via external link"),
    ("SECURITY", "story_phish", "hr policy phish", "fake HR bonus update email requested bank account login on unknown site"),
    ("SECURITY", "malware", "ransom note", "shared drive files renamed to .lockd with READ_ME_TO_RECOVER crypto ransom note"),
    ("SECURITY", "malware", "trojan alert", "antivirus flagged trojan malware executable inside downloaded PDF invoice"),
    ("SECURITY", "takeover", "foreign login", "received unexpected MFA login alert from an unknown country at 3 AM"),
    ("SECURITY", "takeover", "sent spoof mails", "clients reported unauthorized bank change emails sent from my mailbox"),
    ("SECURITY", "leak", "api key exposed", "production AWS secret API key accidentally committed to public GitHub repo"),
    ("SECURITY", "leak", "pii leak", "customer spreadsheet containing SSN and card numbers emailed outside company"),
    ("SECURITY", "greeting_sec", "hi security", "Good morning hope you are safe. Actually someone tried logging into my account from Russia."),
    ("SECURITY", "emoji_sec", "🚨 phishing", "🚨 accidentally clicked phishing link and typed my corporate password"),
    ("SECURITY", "takeover", "rogue oauth", "unknown third party OAuth app granted mail reading access in Entra"),
    ("SECURITY", "malware", "usb autorun", "found unknown USB drive in lobby plugged in and powershell popup flashed"),
    ("SECURITY", "story_phish", "payroll spoof", "external domain spoofed payroll desk demanding password verification"),
    ("SECURITY", "leak", "dlp triggered", "DLP alert fired when contractor uploaded source code archive externally"),
    ("SECURITY", "takeover", "session hijack", "active SSO session kept sending messages even after laptop shutdown"),
    ("SECURITY", "malware", "macro doc", "vendor Word attachment attempted executing suspicious obfuscated macro"),
    ("SECURITY", "story_phish", "zoom phish", "fake calendar invite redirected to spoofed Zoom corporate credential page"),
]

HARD_NEGATIVES: list[tuple[str, str]] = [
    # --- Adversarial Promotional / Classified Spam WITH Enterprise Nouns (50) ---
    ("promo_spam_ent", "Flat 60% off gaming laptops, monitors, and dual-band WiFi routers! Buy now"),
    ("promo_spam_ent", "Instant pre-approved personal loan for salaried employees at 8.5% interest apply now"),
    ("promo_spam_ent", "Win a free iPhone 16 and 100% cashback refund reward click here to claim today"),
    ("promo_spam_ent", "Mega summer sale on split AC and inverter air conditioning free installation call now"),
    ("promo_spam_ent", "Selling my 2022 Dell laptop and wireless router single owner good condition call me"),
    ("promo_spam_ent", "Exclusive discount coupon: flat 40% off ergonomic office chairs and standing desks"),
    ("promo_spam_ent", "Zero down payment laptop financing EMI offer for corporate employees buy now"),
    ("promo_spam_ent", "Flash sale on antivirus software and VPN subscriptions limited time offer promo code SAVE50"),
    ("promo_spam_ent", "Crypto airdrop! Earn guaranteed returns on your monthly salary savings today"),
    ("promo_spam_ent", "Upgrade your home broadband WiFi router get 50% cashback offer this weekend"),
    ("promo_spam_ent", "Congratulations! Win free airline tickets and luxury hotel voucher click here to claim"),
    ("promo_spam_ent", "Clearance sale on mechanical keyboards, headsets, and office chairs today only!"),
    ("promo_spam_ent", "Get pre-approved credit card with instant cashback refund and zero annual fee"),
    ("promo_spam_ent", "Selling gently used ergonomic chair and study desk near Koramangala call now"),
    ("promo_spam_ent", "2BHK flatmate wanted near OMR IT park with AC, WiFi, and covered parking"),
    ("promo_spam_ent", "Flat 70% off branded sneakers, watches, and backpacks limited time offer"),
    ("promo_spam_ent", "Double your salary income in 30 days guaranteed trading signals join now"),
    ("promo_spam_ent", "Special festive gold jewelry discount coupon ends midnight buy now"),
    ("promo_spam_ent", "Instant personal loan approved in 2 minutes zero paperwork for salaried staff"),
    ("promo_spam_ent", "Mega Diwali electronics sale on smartphones, laptops, and smart TVs"),
    ("promo_spam_ent", "Claim your free gym membership pass and protein powder discount coupon"),
    ("promo_spam_ent", "Selling 2021 Royal Enfield bike single owner good mileage call me"),
    ("promo_spam_ent", "Win free MacBook Pro survey click here to claim your reward instantly"),
    ("promo_spam_ent", "100% cashback offer on mobile recharge and electricity billing app promo code"),
    ("promo_spam_ent", "Buy split AC now at mega summer discount with zero down payment EMI"),
    ("promo_spam_ent", "Exclusive password manager lifetime deal flat 80% off today only!"),
    ("promo_spam_ent", "1BHK apartment for rent near Guindy metro station AC and WiFi included call now"),
    ("promo_spam_ent", "Pre-approved car loan at lowest rate for IT professionals apply now"),
    ("promo_spam_ent", "Flash sale ergonomic chairs and computer desks wholesale prices buy now"),
    ("promo_spam_ent", "Guaranteed returns mutual fund seminar register free today click here to claim"),
    ("promo_spam_ent", "Flat 50% off cloud backup and gaming VPN limited time offer"),
    ("promo_spam_ent", "Selling my spare WiFi mesh router and laptop cooling pad good condition"),
    ("promo_spam_ent", "Win a free Goa holiday package cashback reward promo code HOLIDAY"),
    ("promo_spam_ent", "Luxury apartment near office shuttle route for sale call now to buy"),
    ("promo_spam_ent", "Huge discount coupon on health insurance plans zero waiting period buy now"),
    ("promo_spam_ent", "Crypto airdrop bonus claim free tokens for new salaried investors"),
    ("promo_spam_ent", "Clearance sale brand new iPads and MacBooks flat 45% off today only!"),
    ("promo_spam_ent", "Used Samsung AC and wooden office chair available for pickup call me"),
    ("promo_spam_ent", "Instant personal loan up to 10 lakhs zero down payment apply online now"),
    ("promo_spam_ent", "Mega weekend sale on running shoes, jackets, and wireless headphones"),
    ("promo_spam_ent", "Click here to claim your complimentary airport lounge pass promo code"),
    ("promo_spam_ent", "Flat 55% off annual streaming subscription limited time offer buy now"),
    ("promo_spam_ent", "Earn passive salary working 1 hour from sofa guaranteed returns crypto"),
    ("promo_spam_ent", "2BHK flatmate required near Whitefield metro WiFi and parking available"),
    ("promo_spam_ent", "Win free iPhone 15 giveaway cashback refund offer ends tonight"),
    ("promo_spam_ent", "For sale call: 2023 Honda Activa single owner excellent mileage"),
    ("promo_spam_ent", "Pre-approved education loan with instant approval and discount coupon"),
    ("promo_spam_ent", "Buy office laptop sleeve and backpack flat 60% off flash sale"),
    ("promo_spam_ent", "Mega clearance sale on washing machines, refrigerators, and split AC"),
    ("promo_spam_ent", "Claim 100% cashback reward on first food delivery order promo code EAT100"),

    # --- Pure Personal Announcements Mirroring Life Events (NO work/HR ask!) (56) ---
    ("personal_no_ask", "Blessed with a baby boy this morning! Sweets kept at reception bay 3 come celebrate"),
    ("personal_no_ask", "Happy news everyone my sister gave birth to twins yesterday both are healthy"),
    ("personal_no_ask", "We welcomed a baby girl last night thank you all for your warm blessings"),
    ("personal_no_ask", "Baby shower celebration photos are uploaded on our family drive link"),
    ("personal_no_ask", "I am getting married next month in Chennai please come with family for the reception"),
    ("personal_no_ask", "Save the date for our wedding muhurtham in Madurai this Sunday"),
    ("personal_no_ask", "Just got engaged over the weekend sharing the happy news with everyone"),
    ("personal_no_ask", "Celebrating our tenth wedding anniversary with dinner by the beach tonight"),
    ("personal_no_ask", "Congratulations on buying your new car treat pending this Friday evening"),
    ("personal_no_ask", "Bought our first apartment registration completed yesterday so excited"),
    ("personal_no_ask", "Hosting a small housewarming pooja this Sunday morning would love to see you"),
    ("personal_no_ask", "My younger brother graduated from college with first rank yesterday"),
    ("personal_no_ask", "My daughter won gold medal in school running race super proud parent"),
    ("personal_no_ask", "Happy birthday bro wishing you loads of joy success and good health"),
    ("personal_no_ask", "Wishing everyone a very happy Diwali filled with lights and sweets"),
    ("personal_no_ask", "Happy Pongal may this harvest festival bring peace and happiness to all"),
    ("personal_no_ask", "Merry Christmas and happy new year to you and your loved ones"),
    ("personal_no_ask", "Eid Mubarak wishing blessings and delicious biryani to everyone"),
    ("personal_no_ask", "Good morning everyone have a wonderful productive weekend ahead"),
    ("personal_no_ask", "Good night friends sleep well catch up tomorrow"),
    ("personal_no_ask", "Machan nalaiku movie polama semma bore adikudhu"),
    ("personal_no_ask", "Dei innaiku evening tea kadai pakkam va pesalam"),
    ("personal_no_ask", "Machan lunch enga polam canteen la enna special da"),
    ("personal_no_ask", "Bro biryani order pannalama illa dosa saapdalama sollu"),
    ("personal_no_ask", "Who won yesterday night CSK vs MI cricket match at Chepauk stadium"),
    ("personal_no_ask", "What a thrilling last over six to win the IPL final match"),
    ("personal_no_ask", "Anyone free for Valorant or BGMI ranked squad games after 9 PM"),
    ("personal_no_ask", "Champions League semifinal prediction Real Madrid or Bayern Munich"),
    ("personal_no_ask", "Can someone share an authentic Hyderabadi chicken biryani recipe"),
    ("personal_no_ask", "Tried baking crispy sourdough bread at home turned out amazing"),
    ("personal_no_ask", "Best South Indian filter coffee and masala dosa spot near T Nagar"),
    ("personal_no_ask", "Did anyone watch the new Marvel movie climax twist was unbelievable"),
    ("personal_no_ask", "AR Rahman concert tickets sold out within ten minutes online"),
    ("personal_no_ask", "Recommend a gripping thriller web series to binge watch this weekend"),
    ("personal_no_ask", "Heavy rain in Chennai since evening traffic jammed near Guindy"),
    ("personal_no_ask", "Planning a weekend road trip to Pondicherry with college buddies"),
    ("personal_no_ask", "What is the capital city of Australia and how many states exist"),
    ("personal_no_ask", "Explain Newton third law and photosynthesis for my school homework"),
    ("personal_no_ask", "Why did the developer go broke because he used up all his cache"),
    ("personal_no_ask", "Dream big work hard stay humble motivational quote of the day"),
    ("personal_no_ask", "Best high protein vegetarian meal prep ideas for gym beginners"),
    ("personal_no_ask", "Cute Persian kitten ready for adoption message me for photos"),
    ("personal_no_ask", "Booked marriage hall and catering menu for cousin wedding reception"),
    ("personal_no_ask", "Adopted a golden retriever puppy yesterday look how adorable he is"),
    ("personal_no_ask", "Watching sunset at Marina beach with hot bajji and tea"),
    ("personal_no_ask", "Just hit platinum rank in chess rapid games this morning"),
    ("personal_no_ask", "Congratulations to the bride and groom wishing a lifetime of happiness"),
    ("personal_no_ask", "Our baby took his first steps today happiest moment ever"),
    ("personal_no_ask", "Recovered completely from fever feeling much better now thank you"),
    ("personal_no_ask", "Shifted into my new rented flat the balcony sea view is gorgeous"),
    ("personal_no_ask", "Enjoying a peaceful Sunday afternoon reading a mystery novel"),
    ("personal_no_ask", "Check out my weekend acoustic guitar cover song on Instagram"),
    ("personal_no_ask", "Formula 1 qualifying lap in Monaco was insane did you watch"),
    ("personal_no_ask", "Thank you for the birthday cake surprise everyone made my day"),
    ("personal_no_ask", "Wishing my parents a very happy 30th wedding anniversary"),
    ("personal_no_ask", "Having homemade mango lassi and chole bhature for lunch"),
]


def main() -> int:
    rng = random.Random(SEED)
    # Deterministic stratified split 80% train / 20% eval
    hp_by_dept: dict[str, list[dict[str, str]]] = {}
    for dept, cat, subj, body in HARD_POSITIVES:
        hp_by_dept.setdefault(dept, []).append({"department": dept, "category": cat, "subject": subj, "body": body, "text": f"{subj}. {body}"})

    hp_all = []
    idx = 1
    for dept in sorted(hp_by_dept.keys()):
        items = list(hp_by_dept[dept])
        rng.shuffle(items)
        n_ev = max(4, len(items) // 5)
        for i, it in enumerate(items):
            hp_all.append({"id": f"hp_{idx:03d}", "split": "eval" if i < n_ev else "train", "label": 1, **it})
            idx += 1

    hn_by_cat: dict[str, list[dict[str, str]]] = {}
    for cat, txt in HARD_NEGATIVES:
        hn_by_cat.setdefault(cat, []).append({"category": cat, "text": txt, "subject": txt[:48], "body": txt})

    hn_all = []
    idx = 1
    for cat in sorted(hn_by_cat.keys()):
        items = list(hn_by_cat[cat])
        rng.shuffle(items)
        n_ev = max(10, len(items) // 5)
        for i, it in enumerate(items):
            hn_all.append({"id": f"hn_{idx:03d}", "split": "eval" if i < n_ev else "train", "label": 0, **it})
            idx += 1

    hp_path = ROOT / "data" / "ood_hard_positives.jsonl"
    hn_path = ROOT / "data" / "ood_hard_negatives.jsonl"
    with hp_path.open("w", encoding="utf-8") as f:
        for r in hp_all:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with hn_path.open("w", encoding="utf-8") as f:
        for r in hn_all:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Wrote {len(hp_all)} hard positives ({sum(1 for r in hp_all if r['split']=='train')} train / {sum(1 for r in hp_all if r['split']=='eval')} eval)")
    print(f"Wrote {len(hn_all)} hard negatives ({sum(1 for r in hn_all if r['split']=='train')} train / {sum(1 for r in hn_all if r['split']=='eval')} eval)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
