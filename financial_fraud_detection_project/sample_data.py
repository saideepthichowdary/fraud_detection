"""Generate a small illustrative transaction dataset for first-time testing."""
import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(17)
n = 1200
users = [f"U{i:03d}" for i in range(1, 81)]
locations = ["Bengaluru", "Hyderabad", "Chennai", "Mumbai", "Pune"]
types = ["UPI", "Card", "Online", "ATM"]
rows = []
start = pd.Timestamp("2026-01-01", tz="UTC")
for i in range(n):
    user = rng.choice(users)
    fraud = int(rng.random() < 0.075)
    amount = float(rng.lognormal(6.0, 0.55) if not fraud else rng.lognormal(8.0, 0.6))
    hour = int(rng.integers(0, 24) if fraud else rng.choice([8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]))
    day_offset = int(rng.integers(0, 180))
    timestamp = start + pd.Timedelta(days=day_offset, hours=hour, minutes=int(rng.integers(0, 60)))
    location = rng.choice(locations if fraud else locations[:3])
    rows.append({"user_id": user, "amount": round(amount, 2), "timestamp": timestamp.isoformat(),
                 "location": location, "transaction_type": rng.choice(types), "is_fraud": fraud})
df = pd.DataFrame(rows)
out = Path(__file__).parent / "data" / "sample_transactions.csv"
out.parent.mkdir(exist_ok=True)
df.to_csv(out, index=False)
print(f"Created {out} with {len(df)} rows")
