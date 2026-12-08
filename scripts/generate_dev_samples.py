"""Generate small deterministic development samples for IEEE-CIS and IBM AML."""

from __future__ import annotations

import argparse
from pathlib import Path

from finsight.data.synthetic_samples import generate_ibm_aml_sample, generate_ieee_cis_sample


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase 2 development sample CSVs.")
    parser.add_argument("--output-root", type=Path, default=Path("data/samples"))
    parser.add_argument("--rows", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ieee_tx, ieee_id = generate_ieee_cis_sample(args.output_root / "ieee_cis", n_rows=args.rows, seed=args.seed)
    ibm_tx = generate_ibm_aml_sample(args.output_root / "ibm_aml", n_rows=args.rows, seed=args.seed)

    print(f"Generated IEEE-CIS sample: {ieee_tx}, {ieee_id}")
    print(f"Generated IBM AML sample:  {ibm_tx}")


if __name__ == "__main__":
    main()
