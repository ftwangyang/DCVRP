"""Evaluate trained DVNDA models on Table I (synthetic) and Table II (Vienna) benchmarks."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import time

import numpy as np
import torch
from scipy.stats import t as student_t

from env import (
    BENCHMARKS,
    DEFAULT_CUSTOMER_COUNT,
    DEFAULT_DECISION_INTERVALS,
    DEFAULT_DYNAMIC_RATES,
    DEFAULT_VIENNA_PATH,
    SCALE_VEHICLES,
    DCVRPEnvironment,
    generate_evaluation_split,
)
from models import AttentionLearner, IndependentSelector


def evaluate_model(
    checkpoint_path: Path,
    split: dict[float, object],
    device: torch.device,
    vehicle_count: int,
    customer_count: int,
    benchmark: str,
) -> list[dict]:
    """Evaluate a trained DVNDA checkpoint across dynamic rates."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ckpt_m = int(checkpoint.get("vehicle_count", vehicle_count))
    if ckpt_m != vehicle_count:
        raise ValueError(
            f"Checkpoint vehicle_count ({ckpt_m}) != requested vehicle_count ({vehicle_count})."
        )
    selector = IndependentSelector(vehicle_count=vehicle_count)
    model = AttentionLearner(selector, tanh_exploration=10.0)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    model.greedy = True
    model.vehicle_greedy = True
    model = model.to(device)

    if len(split) > 0 and device.type == "cuda":
        first_dataset = next(iter(split.values()))
        warmup_env = DCVRPEnvironment(
            first_dataset,
            nodes=first_dataset.nodes[:2].to(device),
            pending_cost=0.0,
            segment_count=DEFAULT_DECISION_INTERVALS,
        )
        with torch.no_grad():
            model(warmup_env)
        torch.cuda.synchronize(device)

    rows = []
    for rate, dataset in split.items():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start_time = time.perf_counter()
        env = DCVRPEnvironment(
            dataset,
            nodes=dataset.nodes.to(device),
            pending_cost=0.0,
            segment_count=DEFAULT_DECISION_INTERVALS,
        )
        with torch.no_grad():
            model(env)
        distances_t = env.route_distance()
        qos_t = env.qos()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start_time

        distances = distances_t.detach().cpu().numpy()
        qos_values = (100.0 * qos_t).detach().cpu().numpy()

        dist_mean = float(distances.mean())
        dist_sd = float(distances.std(ddof=1)) if len(distances) > 1 else 0.0
        dist_sem = dist_sd / np.sqrt(len(distances))
        ci95 = (
            float(student_t.ppf(0.975, df=len(distances) - 1) * dist_sem)
            if len(distances) > 1
            else 0.0
        )
        qos_mean = float(qos_values.mean())

        rows.append({
            "benchmark": benchmark,
            "method": "DVNDA",
            "rate": rate,
            "distance_mean": dist_mean,
            "distance_sd": dist_sd,
            "dist_sem": dist_sem,
            "ci95_low": dist_mean - ci95,
            "ci95_high": dist_mean + ci95,
            "qos_mean": qos_mean,
            "elapsed_s": elapsed,
            "customer_count": customer_count,
            "vehicle_count": vehicle_count,
            "checkpoint": str(Path(checkpoint_path).name),
        })
    return rows


def print_results(rows: list[dict]):
    """Print Table I / Table II metrics (Cost, QoS, Time)."""
    print("=" * 90)
    print(
        f"{'Benchmark':<10} | {'Scale':<6} | {'Dynamic Rate':<12} | "
        f"{'Cost (Mean +/- SD)':<22} | {'QoS (%)':<8} | {'Time':<5}"
    )
    print("-" * 90)
    for r in rows:
        scale_str = f"n={r['customer_count']}"
        dist_str = f"{r['distance_mean']:.2f} +/- {r['distance_sd']:.2f}"
        qos_str = f"{r['qos_mean']:.2f}%" if r["qos_mean"] < 100.0 else "100.0%"
        time_str = f"{max(1, int(round(r['elapsed_s'])))}s"
        rate_str = f"phi = {r['rate']*100:>4.0f}%"
        print(
            f"{r['benchmark']:<10} | {scale_str:<6} | {rate_str:<12} | "
            f"{dist_str:<22} | {qos_str:<8} | {time_str:<5}"
        )
    print("=" * 90)


def export_results(
    rows: list[dict],
    save_dir: Path,
    device: torch.device,
    seed: int,
    instances: int,
) -> None:
    """Save evaluation results to CSV and JSON in save_dir."""
    save_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    csv_path = save_dir / "evaluation_results.csv"
    fieldnames = [
        "benchmark",
        "scale",
        "vehicle_count",
        "method",
        "phi",
        "measured_cost_mean",
        "measured_cost_sd",
        "measured_cost_sem",
        "ci95_low",
        "ci95_high",
        "measured_qos_percent",
        "wall_time_sec",
        "checkpoint",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({
                "benchmark": r["benchmark"],
                "scale": r["customer_count"],
                "vehicle_count": r["vehicle_count"],
                "method": r["method"],
                "phi": round(r["rate"], 2),
                "measured_cost_mean": round(r["distance_mean"], 4),
                "measured_cost_sd": round(r["distance_sd"], 4),
                "measured_cost_sem": round(r.get("dist_sem", 0.0), 4),
                "ci95_low": round(r["ci95_low"], 4),
                "ci95_high": round(r["ci95_high"], 4),
                "measured_qos_percent": round(r["qos_mean"], 4),
                "wall_time_sec": round(r["elapsed_s"], 4),
                "checkpoint": r.get("checkpoint", ""),
            })
    print(f"Saved CSV results to {csv_path}")

    json_path = save_dir / "evaluation_results.json"
    data_payload = {
        "metadata": {
            "timestamp": timestamp,
            "device": str(device),
            "device_name": device_name,
            "seed": seed,
            "instances_per_rate": instances,
            "total_evaluations": len(rows),
        },
        "records": rows,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data_payload, f, indent=2, ensure_ascii=False)
    print(f"Saved JSON results to {json_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate DVNDA on Table I (synthetic) and Table II (Vienna) benchmarks."
    )
    parser.add_argument(
        "-n",
        "--customer-count",
        type=str,
        default=str(DEFAULT_CUSTOMER_COUNT),
        choices=["20", "35", "50", "all"],
        help="Problem scale: 20, 35, 50, or 'all' (default: 20).",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default="synthetic",
        choices=[*BENCHMARKS, "all"],
        help="Benchmark: synthetic (Table I), vienna (Table II), or all (default: synthetic).",
    )
    parser.add_argument(
        "--vienna-path",
        type=str,
        default=DEFAULT_VIENNA_PATH,
        help=f"Path to Vienna node coordinates CSV (default: {DEFAULT_VIENNA_PATH}).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to checkpoint (single-scale mode only; default: checkpoints/DVNDA[_n{n}].pt).",
    )
    parser.add_argument(
        "--instances",
        type=int,
        default=100,
        help="Number of test instances per dynamic rate (default: 100).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260821,
        help="Random seed for test instance generation (default: 20260821).",
    )
    parser.add_argument(
        "--rates",
        nargs="+",
        type=float,
        default=list(DEFAULT_DYNAMIC_RATES),
        help="Dynamic customer rates (default: 0.10 0.25 0.50 0.75).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Computation device ('cuda' or 'cpu').",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=Path("results"),
        help="Directory to save CSV/JSON evaluation results.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Disable saving evaluation results to disk.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)

    scales = [20, 35, 50] if args.customer_count == "all" else [int(args.customer_count)]
    benchmarks = list(BENCHMARKS) if args.benchmark == "all" else [args.benchmark]

    all_rows: list[dict] = []

    for benchmark in benchmarks:
        for n in scales:
            m = SCALE_VEHICLES[n]
            print(
                f"\n>>> Evaluating DVNDA [{benchmark}] on n={n}, m={m} "
                f"({args.instances} instances/rate, seed={args.seed})"
            )
            split = generate_evaluation_split(
                instances=args.instances,
                dynamic_rates=args.rates,
                customer_count=n,
                vehicle_count=m,
                seed=args.seed,
                benchmark=benchmark,
                vienna_path=args.vienna_path,
            )

            checkpoint_path = args.checkpoint
            if checkpoint_path is None:
                stem = "DVNDA" if n == 20 else f"DVNDA_n{n}"
                checkpoint_path = Path("checkpoints") / f"{stem}.pt"

            if not checkpoint_path.exists():
                print(
                    f"Checkpoint not found at {checkpoint_path}. "
                    f"Train first with: python train.py -n {n}"
                )
                continue

            rows = evaluate_model(
                checkpoint_path,
                split,
                device,
                vehicle_count=m,
                customer_count=n,
                benchmark=benchmark,
            )
            all_rows.extend(rows)

    if all_rows:
        print_results(all_rows)
        if not args.no_save:
            export_results(
                all_rows,
                save_dir=args.save_dir,
                device=device,
                seed=args.seed,
                instances=args.instances,
            )


if __name__ == "__main__":
    main()
