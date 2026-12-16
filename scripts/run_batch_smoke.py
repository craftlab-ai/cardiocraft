"""Run the CardioCraft 5-stage pipeline over a local folder of ECG images (e.g. data/raw/ecg_samples_40)."""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference.pipeline import CardioCraftPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch smoke test for CardioCraft pipeline.")
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path("data/raw/ecg_samples_40"),
        help="Directory containing local ECG images (JPG/PNG).",
    )
    args = parser.parse_args()

    images = sorted(
        p for p in args.dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not images:
        print(f"No images found in {args.dir}")
        return

    pipeline = CardioCraftPipeline()
    approved = 0
    rejected_reasons: dict[str, int] = {}
    latencies: list[float] = []
    pii_redacted_ok = 0
    zero_leakage_ok = 0

    for img_path in images:
        res = pipeline.run(img_path.read_bytes())
        latencies.append(res["latency_ms"])
        if res["status"] == "approved":
            approved += 1
            if res["privacy"]["pii_redacted"]:
                pii_redacted_ok += 1
            if res["privacy"]["header_leakage_score"] == 0.0:
                zero_leakage_ok += 1
        else:
            for r in res["quality"]["reasons"]:
                rejected_reasons[r] = rejected_reasons.get(r, 0) + 1

    total = len(images)
    avg_ms = statistics.mean(latencies)
    p95_ms = sorted(latencies)[int(0.95 * (total - 1))]
    print(f"Total images tested : {total}")
    print(f"Quality gate passed : {approved}/{total} ({approved / total * 100:.1f}%)")
    print(f"PII redacted (OK)   : {pii_redacted_ok}/{approved}")
    print(f"Zero header leakage : {zero_leakage_ok}/{approved}")
    print(f"Latency avg / P95   : {avg_ms:.1f} ms / {p95_ms:.1f} ms")
    if rejected_reasons:
        print(f"Rejection breakdown : {rejected_reasons}")


if __name__ == "__main__":
    main()
