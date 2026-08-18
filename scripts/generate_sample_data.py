"""Generates a synthetic complaints dataset and internal knowledge-base
articles so the pipeline can run end-to-end without real customer data.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CATEGORIES = ["billing", "shipping", "product_defects", "customer_support", "account_access"]
SEVERITIES = ["low", "medium", "high", "critical"]
CHANNELS = ["email", "chat", "phone", "app_review"]

COMPLAINT_TEMPLATES = {
    "billing": [
        "I was charged twice for my {month} subscription.",
        "My invoice shows an incorrect tax amount.",
        "Auto-renewal charged me after I cancelled.",
    ],
    "shipping": [
        "My order has been stuck in transit for over a week.",
        "Package arrived damaged.",
        "Tracking shows delivered but I never received it.",
    ],
    "product_defects": [
        "The device stopped working after two days.",
        "Received a unit with a cracked screen out of the box.",
        "Battery drains within an hour of full charge.",
    ],
    "customer_support": [
        "Support hasn't responded to my ticket in 5 days.",
        "Was transferred four times without resolution.",
        "Chat agent closed my ticket without solving the issue.",
    ],
    "account_access": [
        "I can't log in even after resetting my password.",
        "Two-factor authentication code never arrives.",
        "My account was locked with no explanation.",
    ],
}


def generate_complaints(seed: int = 42) -> None:
    random.seed(seed)
    rows = []
    complaint_id = 1

    # Target month: intentionally imbalanced so category ranking is meaningful.
    weights = {"billing": 14, "shipping": 9, "product_defects": 6, "customer_support": 5, "account_access": 2}
    for category, count in weights.items():
        for _ in range(count):
            rows.append(_make_row(complaint_id, category, "2026-08", day_range=(1, 13)))
            complaint_id += 1

    # A prior month, so long-term memory has something to compare against.
    prior_weights = {"billing": 11, "shipping": 7, "product_defects": 4, "customer_support": 6, "account_access": 3}
    for category, count in prior_weights.items():
        for _ in range(count):
            rows.append(_make_row(complaint_id, category, "2026-07", day_range=(1, 31)))
            complaint_id += 1

    out_path = DATA_DIR / "complaints.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["complaint_id", "date", "category", "severity", "channel", "text"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out_path} ({len(rows)} rows)")


def _make_row(complaint_id: int, category: str, month: str, day_range: tuple[int, int]) -> dict:
    day = random.randint(*day_range)
    template = random.choice(COMPLAINT_TEMPLATES[category])
    return {
        "complaint_id": f"C{complaint_id:04d}",
        "date": f"{month}-{day:02d}",
        "category": category,
        "severity": random.choices(SEVERITIES, weights=[3, 4, 2, 1])[0],
        "channel": random.choice(CHANNELS),
        "text": template.format(month="August"),
    }


KNOWLEDGE_BASE_ARTICLES = {
    "billing_issues.md": """# Billing Discrepancies and Duplicate Charges

Root causes historically traced to: (1) the subscription renewal job
double-firing when a plan is changed mid-cycle, and (2) tax calculation
using a stale regional rate table. Prior resolution: proactive refund
issued within 3 business days once a duplicate charge is confirmed
against the payment gateway log, plus a customer-facing apology credit
for cases involving more than one duplicate charge.
""",
    "shipping_issues.md": """# Shipping Delays and Damaged Packages

Delays concentrate on carrier routes with a single regional hub; damage
reports correlate with insufficient packaging for glass/screen
components. Prior resolution: reship at no cost for damaged items,
and add proactive delay notifications for any shipment exceeding the
carrier's committed SLA by more than 48 hours.
""",
    "product_defects.md": """# Recurring Product Defects

Historically, defect clusters have traced back to a single
manufacturing batch or firmware version rather than a systemic design
issue. Prior resolution: cross-reference the affected unit's serial
number against known bad batches before offering a replacement, and
escalate to the hardware team if more than five units from the same
batch are reported.
""",
    "customer_support.md": """# Support Response Time and Resolution Gaps

Common root cause: tickets requiring cross-team handoff (billing +
technical) get bounced between queues without a single owner. Prior
resolution: assign a single case owner for any ticket that touches more
than one internal team, and set an internal SLA of 24 hours for first
response regardless of queue.
""",
    "account_access.md": """# Login and Account Access Issues

Two-factor code delivery failures have previously been traced to SMS
provider throttling during traffic spikes. Account lockouts are
sometimes triggered by the fraud-detection system's false positives on
new-device logins. Prior resolution: offer an email-based 2FA fallback,
and add a manual unlock path via support for confirmed false-positive
lockouts.
""",
}


def generate_knowledge_base() -> None:
    kb_dir = DATA_DIR / "knowledge_base"
    kb_dir.mkdir(parents=True, exist_ok=True)
    for filename, content in KNOWLEDGE_BASE_ARTICLES.items():
        path = kb_dir / filename
        path.write_text(content, encoding="utf-8")
        print(f"wrote {path}")


if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    generate_complaints()
    generate_knowledge_base()
