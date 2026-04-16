#!/usr/bin/env python3
"""
Score a transaction from the command line.

Usage:
  python score.py example_input.json              # score all examples in file
  python score.py transaction.json                 # score a single transaction
  python score.py --amount 499.99 --hour 3 ...     # score from flags
  echo '{"amount":499.99,...}' | python score.py -  # score from stdin

Requires: lightgbm, numpy
"""

import argparse
import json
import math
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

BUNDLE = Path(__file__).resolve().parent

FEATURE_COLS = [
    "amount", "hour_of_day", "day_of_week",
    "is_prepaid", "is_commercial", "provider_risk_score", "card_type",
    "avs_status", "cvc_status",
    "fp_bot", "fp_emulator", "fp_rooted", "fp_tampering", "fp_suspect_score",
    "fp_incognito", "fp_high_activity", "fp_anti_detect", "fp_dev_tools",
    "fp_location_spoofing", "fp_mitm", "fp_frida", "fp_cloned_app",
    "fp_virtual_machine",
    "fp_vpn", "fp_vpn_confidence", "fp_vpn_tz_mismatch", "fp_vpn_os_mismatch",
    "fp_public_vpn", "fp_proxy", "fp_proxy_type", "fp_tor", "fp_datacenter",
    "fp_ip_blocklisted",
    "sender_total_txns", "sender_total_captured", "sender_total_declined",
    "sender_total_challenged", "sender_card_count",
    "card_declines_24h", "ip_declines_7d", "ip_captures_7d", "ip_cards_24h",
    "visitor_cards_total", "visitor_names_total", "visitor_declines_total",
    "visitor_captures_total",
    "name_cards_total", "name_visitors_total", "name_declines_total",
    "name_captures_total",
    "is_agent_device",
    "sender_capture_ratio", "sender_days_active", "ip_decline_rate_7d",
    "amount_log",
]

DEFAULTS = {
    "amount": 0, "hour_of_day": 12, "day_of_week": 3,
    "is_prepaid": 0, "is_commercial": 0, "provider_risk_score": 10,
    "card_type": 0, "avs_status": 0, "cvc_status": 0,
    "fp_bot": 0, "fp_emulator": 0, "fp_rooted": 0, "fp_tampering": 0,
    "fp_suspect_score": 0, "fp_incognito": 0, "fp_high_activity": 0,
    "fp_anti_detect": 0, "fp_dev_tools": 0, "fp_location_spoofing": 0,
    "fp_mitm": 0, "fp_frida": 0, "fp_cloned_app": 0, "fp_virtual_machine": 0,
    "fp_vpn": 0, "fp_vpn_confidence": 0.0, "fp_vpn_tz_mismatch": 0,
    "fp_vpn_os_mismatch": 0, "fp_public_vpn": 0, "fp_proxy": 0,
    "fp_proxy_type": 0, "fp_tor": 0, "fp_datacenter": 0, "fp_ip_blocklisted": 0,
    "sender_total_txns": 10, "sender_total_captured": 8,
    "sender_total_declined": 1, "sender_total_challenged": 0,
    "sender_card_count": 1, "card_declines_24h": 0, "ip_declines_7d": 0,
    "ip_captures_7d": 5, "ip_cards_24h": 1,
    "visitor_cards_total": 1, "visitor_names_total": 1,
    "visitor_declines_total": 0, "visitor_captures_total": 5,
    "name_cards_total": 1, "name_visitors_total": 1,
    "name_declines_total": 0, "name_captures_total": 5,
    "is_agent_device": 0,
    "sender_capture_ratio": 0.8, "sender_days_active": 60,
    "ip_decline_rate_7d": 0.0, "amount_log": 0.0,
}

RISK_LEVELS = [
    (76, 100, "CRITICAL", "BLOCK"),
    (51, 75, "HIGH", "CHALLENGE"),
    (26, 50, "MEDIUM", "REVIEW"),
    (0, 25, "LOW", "PROCEED"),
]


def load():
    model = lgb.Booster(model_file=str(BUNDLE / "model.txt"))
    with open(BUNDLE / "label_encoders.json") as f:
        encoders = json.load(f)
    return model, encoders


def encode_categoricals(txn, encoders):
    """Encode string categorical values to integers using encoder maps."""
    for col, mapping in encoders.items():
        if col in txn and isinstance(txn[col], str):
            val = txn[col].lower()
            if val in mapping:
                txn[col] = mapping[val]
            else:
                print(f"  Warning: unknown {col}='{val}', valid: {list(mapping.keys())}")
                txn[col] = 0
    return txn


def compute_derived(txn):
    """Fill derived fields if missing."""
    if "amount_log" not in txn or txn["amount_log"] == 0:
        txn["amount_log"] = round(math.log1p(txn.get("amount", 0)), 4)
    if "sender_capture_ratio" not in txn:
        st = max(txn.get("sender_total_txns", 1), 1)
        txn["sender_capture_ratio"] = round(txn.get("sender_total_captured", 0) / st, 3)
    if "ip_decline_rate_7d" not in txn:
        d = txn.get("ip_declines_7d", 0)
        c = txn.get("ip_captures_7d", 0)
        txn["ip_decline_rate_7d"] = round(d / max(d + c, 1), 3)
    return txn


def risk_level(score):
    for lo, hi, level, action in RISK_LEVELS:
        if lo <= score <= hi:
            return level, action
    return "LOW", "PROCEED"


def score_transaction(model, txn):
    features = [float(txn.get(col, DEFAULTS.get(col, 0))) for col in FEATURE_COLS]
    prob = model.predict([features])[0]
    score = int(prob * 100)
    level, action = risk_level(score)
    return {"probability": round(float(prob), 6), "score": score,
            "risk_level": level, "action": action}


def print_result(label, result):
    score = result["score"]
    level = result["risk_level"]
    action = result["action"]
    prob = result["probability"]
    bar = "█" * (score // 2) + "░" * (50 - score // 2)
    print(f"\n  {label}")
    print(f"  Score:       {score}/100  [{bar}]")
    print(f"  Probability: {prob:.4f}")
    print(f"  Risk:        {level}")
    print(f"  Action:      {action}")


def main():
    parser = argparse.ArgumentParser(
        description="Score a transaction for fraud risk.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python score.py example_input.json
  python score.py --amount 2500 --hour-of-day 3 --fp-vpn 1 --fp-tor 1
  echo '{"amount":500}' | python score.py -
  python score.py --json '{"amount":9999,"fp_bot":1,"card_declines_24h":12}'
""",
    )
    parser.add_argument("file", nargs="?", help="JSON file with transaction(s), or '-' for stdin")
    parser.add_argument("--json", dest="json_str", help="Inline JSON transaction")
    parser.add_argument("--amount", type=float)
    parser.add_argument("--hour-of-day", type=int)
    parser.add_argument("--day-of-week", type=int)
    parser.add_argument("--card-type", type=str)
    parser.add_argument("--avs-status", type=str)
    parser.add_argument("--cvc-status", type=str)
    parser.add_argument("--provider-risk-score", type=int)
    parser.add_argument("--fp-bot", type=int)
    parser.add_argument("--fp-emulator", type=int)
    parser.add_argument("--fp-vpn", type=int)
    parser.add_argument("--fp-tor", type=int)
    parser.add_argument("--fp-proxy", type=int)
    parser.add_argument("--fp-datacenter", type=int)
    parser.add_argument("--fp-ip-blocklisted", type=int)
    parser.add_argument("--fp-suspect-score", type=int)
    parser.add_argument("--fp-tampering", type=int)
    parser.add_argument("--fp-incognito", type=int)
    parser.add_argument("--fp-rooted", type=int)
    parser.add_argument("--card-declines-24h", type=int)
    parser.add_argument("--ip-declines-7d", type=int)
    parser.add_argument("--ip-cards-24h", type=int)
    parser.add_argument("--sender-total-txns", type=int)
    parser.add_argument("--sender-days-active", type=int)
    parser.add_argument("--output-json", action="store_true", help="Output as JSON")

    args = parser.parse_args()
    model, encoders = load()

    transactions = []

    if args.file:
        if args.file == "-":
            data = json.load(sys.stdin)
        else:
            with open(args.file) as f:
                data = json.load(f)
        if isinstance(data, list):
            transactions = [(f"Transaction {i+1}", t) for i, t in enumerate(data)]
        elif isinstance(data, dict):
            # Check if it's a dict of named transactions (like example_input.json)
            if all(isinstance(v, dict) for v in data.values()):
                transactions = list(data.items())
            else:
                transactions = [("Transaction", data)]
    elif args.json_str:
        data = json.loads(args.json_str)
        transactions = [("Transaction", data)]
    else:
        # Build from flags
        txn = dict(DEFAULTS)
        flag_map = {
            "amount": "amount", "hour_of_day": "hour_of_day",
            "day_of_week": "day_of_week", "card_type": "card_type",
            "avs_status": "avs_status", "cvc_status": "cvc_status",
            "provider_risk_score": "provider_risk_score",
            "fp_bot": "fp_bot", "fp_emulator": "fp_emulator",
            "fp_vpn": "fp_vpn", "fp_tor": "fp_tor",
            "fp_proxy": "fp_proxy", "fp_datacenter": "fp_datacenter",
            "fp_ip_blocklisted": "fp_ip_blocklisted",
            "fp_suspect_score": "fp_suspect_score",
            "fp_tampering": "fp_tampering", "fp_incognito": "fp_incognito",
            "fp_rooted": "fp_rooted",
            "card_declines_24h": "card_declines_24h",
            "ip_declines_7d": "ip_declines_7d",
            "ip_cards_24h": "ip_cards_24h",
            "sender_total_txns": "sender_total_txns",
            "sender_days_active": "sender_days_active",
        }
        for attr, col in flag_map.items():
            val = getattr(args, attr, None)
            if val is not None:
                txn[col] = val
        transactions = [("Transaction", txn)]

    results = []
    for label, txn in transactions:
        txn = encode_categoricals(txn, encoders)
        txn = compute_derived(txn)
        result = score_transaction(model, txn)
        results.append({"label": label, **result})
        if not args.output_json:
            print_result(label, result)

    if args.output_json:
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
