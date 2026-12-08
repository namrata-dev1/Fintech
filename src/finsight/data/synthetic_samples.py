"""Deterministic small/synthetic dataset generators matching IEEE-CIS and IBM AML schemas."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def generate_ieee_cis_sample(
    output_dir: str | Path,
    n_rows: int = 1200,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Generate small IEEE-CIS-shaped train_transaction.csv and train_identity.csv files."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    tx_ids = np.arange(2987000, 2987000 + n_rows, dtype=np.int64)
    # Relative seconds elapsed from an undisclosed reference origin (not a calendar timestamp)
    dt_steps = rng.integers(5, 3600, size=n_rows)
    transaction_dt = 86400 + np.cumsum(dt_steps)

    cards = rng.choice([1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010], size=n_rows)
    addrs = rng.choice([123.0, 204.0, 315.0, 441.0, np.nan], size=n_rows, p=[0.25, 0.25, 0.2, 0.2, 0.1])
    products = rng.choice(["W", "H", "C", "S", "R"], size=n_rows, p=[0.65, 0.10, 0.12, 0.05, 0.08])
    p_emails = rng.choice(
        ["gmail.com", "yahoo.com", "hotmail.com", "anonymous.com", None],
        size=n_rows,
        p=[0.45, 0.20, 0.15, 0.10, 0.10],
    )
    r_emails = rng.choice(
        ["gmail.com", "yahoo.com", None],
        size=n_rows,
        p=[0.25, 0.10, 0.65],
    )
    amounts = np.round(rng.lognormal(mean=4.1, sigma=0.95, size=n_rows), 2)

    # Inject higher fraud risk for specific patterns (anonymous email + high amount + C/H product)
    fraud_logits = (
        -3.8
        + 1.3 * (pd.Series(p_emails) == "anonymous.com").to_numpy(dtype=float)
        + 1.1 * np.isin(products, ["C", "H"]).astype(float)
        + 0.9 * (amounts > 250.0).astype(float)
        + 0.7 * np.isin(cards, [1009, 1010]).astype(float)
    )
    fraud_probs = 1.0 / (1.0 + np.exp(-fraud_logits))
    is_fraud = (rng.random(n_rows) < fraud_probs).astype(np.int8)

    tx_df = pd.DataFrame(
        {
            "TransactionID": tx_ids,
            "isFraud": is_fraud,
            "TransactionDT": transaction_dt,
            "TransactionAmt": amounts,
            "ProductCD": products,
            "card1": cards,
            "card2": rng.choice([111.0, 222.0, 333.0, np.nan], size=n_rows, p=[0.4, 0.3, 0.2, 0.1]),
            "card4": rng.choice(["visa", "mastercard", "discover"], size=n_rows, p=[0.6, 0.35, 0.05]),
            "card6": rng.choice(["debit", "credit"], size=n_rows, p=[0.7, 0.3]),
            "addr1": addrs,
            "addr2": np.where(np.isnan(addrs), np.nan, 87.0),
            "P_emaildomain": p_emails,
            "R_emaildomain": r_emails,
            "C1": rng.integers(1, 8, size=n_rows).astype(float),
            "C2": rng.integers(1, 6, size=n_rows).astype(float),
            "D1": np.where(rng.random(n_rows) < 0.15, np.nan, rng.integers(0, 400, size=n_rows).astype(float)),
            "V1": np.where(rng.random(n_rows) < 0.25, np.nan, rng.normal(1.0, 0.2, size=n_rows).round(4)),
            "V2": np.where(rng.random(n_rows) < 0.25, np.nan, rng.integers(0, 3, size=n_rows).astype(float)),
        }
    )

    # ~35% of transactions carry identity rows (realistic left-join missingness)
    id_mask = rng.random(n_rows) < 0.35
    id_tx_ids = tx_ids[id_mask]
    n_id = len(id_tx_ids)
    id_df = pd.DataFrame(
        {
            "TransactionID": id_tx_ids,
            "DeviceType": rng.choice(["desktop", "mobile", None], size=n_id, p=[0.5, 0.45, 0.05]),
            "DeviceInfo": rng.choice(
                ["Windows", "iOS Device", "MacOS", "SM-G960F", None],
                size=n_id,
                p=[0.35, 0.25, 0.15, 0.15, 0.10],
            ),
            "id_01": rng.normal(-5.0, 10.0, size=n_id).round(2),
            "id_30": rng.choice(["Windows 10", "iOS 12.1", "Mac OS X", None], size=n_id),
            "id_31": rng.choice(["chrome 70.0", "mobile safari 12.0", "firefox 63.0", None], size=n_id),
        }
    )

    tx_path = out / "train_transaction.csv"
    id_path = out / "train_identity.csv"
    tx_df.to_csv(tx_path, index=False)
    id_df.to_csv(id_path, index=False)
    return tx_path, id_path


def generate_ibm_aml_sample(
    output_dir: str | Path,
    n_rows: int = 1200,
    seed: int = 42,
) -> Path:
    """Generate a small IBM AML HI-Small-shaped CSV with calendar timestamps and multi-bank accounts."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    base_ts = datetime(2022, 9, 1, 0, 0, 0, tzinfo=timezone.utc)
    offsets_sec = np.cumsum(rng.integers(30, 1800, size=n_rows))
    timestamps = [(base_ts + timedelta(seconds=int(s))).strftime("%Y/%m/%d %H:%M") for s in offsets_sec]

    banks = ["001", "002", "003", "010", "020"]
    accounts = [f"800{i:03d}" for i in range(1, 41)]

    from_banks = rng.choice(banks, size=n_rows)
    to_banks = rng.choice(banks, size=n_rows)
    from_accts = rng.choice(accounts, size=n_rows)
    to_accts = rng.choice(accounts, size=n_rows)

    # Ensure non-trivial self-loop avoidance on most rows
    same_mask = (from_banks == to_banks) & (from_accts == to_accts)
    to_accts[same_mask] = "800099"

    currencies = rng.choice(["US Dollar", "Euro", "UK Pound"], size=n_rows, p=[0.75, 0.15, 0.10])
    formats = rng.choice(["ACH", "Wire", "Cheque", "Credit Card", "Reinvestment"], size=n_rows)
    amount_paid = np.round(rng.lognormal(mean=6.5, sigma=1.2, size=n_rows), 2)
    # Slight FX variation when currencies differ; identical otherwise
    recv_curr = np.where(rng.random(n_rows) < 0.9, currencies, "Euro")
    amount_recv = np.where(currencies == recv_curr, amount_paid, np.round(amount_paid * 0.92, 2))

    # Inject small laundering motifs (fan-out / layering accounts 800039, 800040 via Wire/ACH)
    launder_signal = (
        np.isin(from_accts, ["800039", "800040"]) & np.isin(formats, ["Wire", "ACH"]) & (amount_paid > 1500.0)
    )
    is_laundering = np.where(launder_signal | (rng.random(n_rows) < 0.008), 1, 0).astype(np.int8)

    df = pd.DataFrame(
        {
            "Timestamp": timestamps,
            "From Bank": from_banks,
            "Account": from_accts,
            "To Bank": to_banks,
            "Account.1": to_accts,
            "Amount Received": amount_recv,
            "Receiving Currency": recv_curr,
            "Amount Paid": amount_paid,
            "Payment Currency": currencies,
            "Payment Format": formats,
            "Is Laundering": is_laundering,
        }
    )

    out_path = out / "HI-Small_Trans.csv"
    df.to_csv(out_path, index=False)
    return out_path
