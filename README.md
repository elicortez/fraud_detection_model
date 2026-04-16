# Fraud Scoring Model

LightGBM binary classifier for transaction fraud detection.

## Files

| File | Purpose |
|---|---|
| `model.txt` | LightGBM model (native text format) |
| `model_schema.json` | JSON Schema describing all 55 input features |
| `label_encoders.json` | Categorical feature → integer mappings |
| `example_input.json` | Sample legit + fraud transaction |
| `score.py` | CLI scoring script (self-contained) |

## Command Line Usage

```bash
# Install dependencies
pip install lightgbm numpy

# Score the bundled examples
python score.py example_input.json

# Score a quick transaction from flags (unset fields use safe defaults)
python score.py --amount 2500 --hour-of-day 3 --fp-vpn 1 --fp-tor 1

# Score inline JSON
python score.py --json '{"amount": 9999, "fp_bot": 1, "card_declines_24h": 12}'

# Score from a JSON file
python score.py my_transaction.json

# Pipe from stdin
echo '{"amount": 500, "card_type": "visa"}' | python score.py -

# Get JSON output (for piping to other tools)
python score.py example_input.json --output-json
```

### Input format

You can provide a full 57-feature object, or just the fields you care about — everything else defaults to safe/normal values. Categorical fields like `card_type` accept strings (`"visa"`, `"mastercard"`) and are encoded automatically. Derived fields (`amount_log`, `sender_capture_ratio`, `ip_decline_rate_7d`) are computed if omitted.

### Output

```
  legit_example
  Score:       2/100  [█░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░]
  Probability: 0.0234
  Risk:        LOW
  Action:      PROCEED
```

## Quick Start (Python library usage)

```python
import json
import lightgbm as lgb
import numpy as np

# Load model
model = lgb.Booster(model_file="model.txt")

# Load encoders
with open("label_encoders.json") as f:
    encoders = json.load(f)

# Prepare a transaction (57 features)
txn = {
    "amount": 149.99,
    "hour_of_day": 14,
    "day_of_week": 2,
    "card_type": encoders["card_type"]["visa"],        # encode categoricals
    "avs_status": encoders["avs_status"]["match"],
    "cvc_status": encoders["cvc_status"]["match"],
    "fp_proxy_type": encoders["fp_proxy_type"]["none"],
    "is_prepaid": 0,
    "is_commercial": 0,
    "provider_risk_score": 12,
    "fp_bot": 0, "fp_emulator": 0, "fp_rooted": 0,
    "fp_tampering": 0, "fp_suspect_score": 5,
    "fp_incognito": 0, "fp_high_activity": 0,
    "fp_anti_detect": 0, "fp_dev_tools": 0,
    "fp_location_spoofing": 0, "fp_mitm": 0,
    "fp_frida": 0, "fp_cloned_app": 0, "fp_virtual_machine": 0,
    "fp_vpn": 0, "fp_vpn_confidence": 0.05,
    "fp_vpn_tz_mismatch": 0, "fp_vpn_os_mismatch": 0,
    "fp_public_vpn": 0, "fp_proxy": 0, "fp_tor": 0,
    "fp_datacenter": 0, "fp_ip_blocklisted": 0,
    "sender_total_txns": 45, "sender_total_captured": 40,
    "sender_total_declined": 2, "sender_total_challenged": 1,
    "sender_card_count": 2,
    "card_declines_24h": 0, "ip_declines_7d": 1,
    "ip_captures_7d": 10, "ip_cards_24h": 1,
    "visitor_cards_total": 1, "visitor_names_total": 1,
    "visitor_declines_total": 0, "visitor_captures_total": 15,
    "name_cards_total": 2, "name_visitors_total": 1,
    "name_declines_total": 0, "name_captures_total": 20,
    "is_agent_device": 0,
    "sender_capture_ratio": 0.889,
    "sender_days_active": 120,
    "ip_decline_rate_7d": 0.091,
    "amount_log": 5.0106,          # = log1p(149.99)
}

# Score
features = [txn[col] for col in ["amount", "hour_of_day", "day_of_week", "is_prepaid", "is_commercial", "provider_risk_score", "card_type", "avs_status", "cvc_status", "fp_bot", "fp_emulator", "fp_rooted", "fp_tampering", "fp_suspect_score", "fp_incognito", "fp_high_activity", "fp_anti_detect", "fp_dev_tools", "fp_location_spoofing", "fp_mitm", "fp_frida", "fp_cloned_app", "fp_virtual_machine", "fp_vpn", "fp_vpn_confidence", "fp_vpn_tz_mismatch", "fp_vpn_os_mismatch", "fp_public_vpn", "fp_proxy", "fp_proxy_type", "fp_tor", "fp_datacenter", "fp_ip_blocklisted", "sender_total_txns", "sender_total_captured", "sender_total_declined", "sender_total_challenged", "sender_card_count", "card_declines_24h", "ip_declines_7d", "ip_captures_7d", "ip_cards_24h", "visitor_cards_total", "visitor_names_total", "visitor_declines_total", "visitor_captures_total", "name_cards_total", "name_visitors_total", "name_declines_total", "name_captures_total", "is_agent_device", "sender_capture_ratio", "sender_days_active", "ip_decline_rate_7d", "amount_log"]]
fraud_prob = model.predict([features])[0]
fraud_score = int(fraud_prob * 100)
print(f"Fraud probability: {fraud_prob:.4f}")
print(f"Fraud score: {fraud_score}/100")
```

## Requirements

```
lightgbm>=4.0
numpy
```

## Notes

- `model.txt` is a plain-text LightGBM model — no pickle, safe to inspect
- Categorical features must be integer-encoded using `label_encoders.json`
- Boolean features are 0/1 integers
- `amount_log` must be precomputed as `log1p(amount)`
- `sender_capture_ratio` = `sender_total_captured / max(sender_total_txns, 1)`
- `ip_decline_rate_7d` = `ip_declines_7d / max(ip_declines_7d + ip_captures_7d, 1)`
- Output is a probability [0, 1]; multiply by 100 for a 0-100 score
