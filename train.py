"""Train DVNDA for DCVRP (Table I and Table II scales: n = 20, 35, 50)."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

if os.name != "nt":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from scipy.stats import ttest_rel
from torch.nn.utils import clip_grad_norm_
from torch.optim import Adam

from env import (
    DEFAULT_CUSTOMER_COUNT,
    DEFAULT_DECISION_INTERVALS,
    DEFAULT_DYNAMIC_RATES,
    SCALE_VEHICLES,
    DCVRPDataset,
    DCVRPEnvironment,
    generate_dataset,
    generate_evaluation_split,
    set_seed,
)
from models import AttentionLearner, IndependentSelector

DEFAULT_PENALTY = 5.0
DEFAULT_TANH_CLIP = 10.0


def merge_datasets(parts: list[DCVRPDataset]) -> DCVRPDataset:
    """Stack per-phi validation sets for one paired t-test."""
    first = parts[0]
    return DCVRPDataset(
        vehicle_count=first.veh_count,
        vehicle_capacity=first.veh_capa,
        vehicle_speed=first.veh_speed,
        nodes=torch.cat([part.nodes.detach().cpu() for part in parts], dim=0),
    )


def repeat_rollout_batch(data: DCVRPDataset, repeats: int) -> DCVRPDataset:
    """Expand a batch for parallel independent policy rollouts."""
    if repeats < 1:
        raise ValueError("repeats must be at least one")
    mask = None
    if data.cust_mask is not None:
        mask = data.cust_mask.repeat_interleave(repeats, dim=0)
    return DCVRPDataset(
        vehicle_count=data.veh_count,
        vehicle_capacity=data.veh_capa,
        vehicle_speed=data.veh_speed,
        nodes=data.nodes.repeat_interleave(repeats, dim=0),
        customer_mask=mask,
    )


def _one_sided_paired_ttest(candidate: np.ndarray, baseline: np.ndarray) -> float:
    """One-sided paired t-test testing whether candidate outperforms baseline."""
    res = ttest_rel(candidate, baseline, alternative="greater")
    return float(res.pvalue)


class RolloutBaseline:
    """Greedy rollout baseline for REINFORCE variance reduction."""

    def __init__(
        self,
        model: AttentionLearner,
        device: torch.device,
        vehicle_count: int,
    ):
        selector = IndependentSelector(vehicle_count=vehicle_count)
        self.model = AttentionLearner(
            selector, tanh_exploration=DEFAULT_TANH_CLIP
        ).to(device)
        self.model.load_state_dict(model.state_dict())
        self.model.eval()
        self.model.greedy = True
        self.model.vehicle_greedy = True
        self.device = device
        self.vehicle_count = vehicle_count

    def _env(self, data: DCVRPDataset) -> DCVRPEnvironment:
        return DCVRPEnvironment(
            data,
            nodes=data.nodes.to(self.device),
            pending_cost=DEFAULT_PENALTY,
            segment_count=DEFAULT_DECISION_INTERVALS,
        )

    @torch.no_grad()
    def eval(self, data: DCVRPDataset) -> torch.Tensor:
        """Compute greedy rollout returns for a batch."""
        env = self._env(data)
        _, _, rewards = self.model(env)
        return torch.stack(rewards).sum(dim=0)

    @torch.no_grad()
    def validate_and_update(
        self,
        candidate: AttentionLearner,
        val_dataset: DCVRPDataset,
        alpha: float = 0.05,
    ) -> bool:
        """Update baseline if candidate is significantly better on validation data."""
        selector = IndependentSelector(vehicle_count=self.vehicle_count)
        candidate_eval = AttentionLearner(
            selector, tanh_exploration=DEFAULT_TANH_CLIP
        ).to(self.device)
        candidate_eval.load_state_dict(candidate.state_dict())
        candidate_eval.eval()
        candidate_eval.greedy = True
        candidate_eval.vehicle_greedy = True

        env_c = self._env(val_dataset)
        _, _, r_c = candidate_eval(env_c)
        returns_candidate = torch.stack(r_c).sum(dim=0).squeeze(-1).cpu().numpy()

        env_b = self._env(val_dataset)
        _, _, r_b = self.model(env_b)
        returns_baseline = torch.stack(r_b).sum(dim=0).squeeze(-1).cpu().numpy()

        p_val = _one_sided_paired_ttest(returns_candidate, returns_baseline)
        if returns_candidate.mean() > returns_baseline.mean() and p_val < alpha:
            self.model.load_state_dict(candidate_eval.state_dict())
            return True
        return False


def parse_args():
    parser = argparse.ArgumentParser(description="Train DVNDA for DCVRP.")
    parser.add_argument(
        "-n",
        "--customer-count",
        type=int,
        default=DEFAULT_CUSTOMER_COUNT,
        choices=sorted(SCALE_VEHICLES.keys()),
        help="Number of customers: 20 (m=4), 35 (m=7), or 50 (m=10).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Total training epochs (default: 100).",
    )
    parser.add_argument(
        "--steps-per-epoch",
        type=int,
        default=None,
        help="Iterations per epoch (default: 1000 for n=20, 500 for n=35/50).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Training batch size (default: 100 for n=20, 50 for n=35/50).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Adam learning rate (default: 1e-4).",
    )
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=2.0,
        help="Global gradient norm clipping threshold (default: 2.0).",
    )
    parser.add_argument(
        "--val-size",
        type=int,
        default=100,
        help="Validation set size per dynamic rate (default: 100).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="Random seed (default: 1234).",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Checkpoint path to resume training from.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("checkpoints"),
        help="Directory to save trained checkpoints.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Computation device ('cuda' or 'cpu').",
    )
    parser.add_argument(
        "--rollouts",
        type=int,
        default=3,
        help="Sampled policy rollouts per training instance (default: 3).",
    )
    parser.add_argument(
        "--serial-rollouts",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Accumulate gradients across individual rollouts to reduce GPU memory.",
    )
    return parser.parse_args()


def train(args):
    set_seed(args.seed)
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    customer_count = int(args.customer_count)
    vehicle_count = SCALE_VEHICLES[customer_count]
    batch_size = args.batch_size or (100 if customer_count == 20 else 50)
    steps_per_epoch = args.steps_per_epoch or (1000 if customer_count == 20 else 500)

    serial_rollouts = bool(args.serial_rollouts)
    if (
        not serial_rollouts
        and device.type == "cuda"
        and customer_count >= 50
        and args.rollouts > 1
    ):
        total_vram_gb = (
            torch.cuda.get_device_properties(device).total_memory / (1024**3)
        )
        if total_vram_gb < 18.0:
            serial_rollouts = True

    stem = "DVNDA" if customer_count == 20 else f"DVNDA_n{customer_count}"
    checkpoint_path = args.output_dir / f"{stem}.pt"
    last_checkpoint_path = args.output_dir / f"{stem}_last.pt"

    print("=" * 78)
    print(f"  Method: DVNDA | n={customer_count}, m={vehicle_count}")
    print(
        f"  Training: {args.epochs} epochs, {steps_per_epoch} steps/epoch, "
        f"batch={batch_size}, rollouts={args.rollouts} (serial={serial_rollouts})"
    )
    print(
        f"  Seed: {args.seed} | Device: {device} | "
        f"Optimizer: Adam (lr={args.lr}, grad_clip={args.max_grad_norm})"
    )
    print("=" * 78, flush=True)

    selector = IndependentSelector(vehicle_count=vehicle_count)
    model = AttentionLearner(
        selector=selector,
        customer_feature_size=5,
        model_size=128,
        layer_count=3,
        head_count=8,
        ff_size=512,
        tanh_exploration=DEFAULT_TANH_CLIP,
    ).to(device)

    optimizer = Adam(model.parameters(), lr=args.lr)

    start_epoch = 1
    best_val_dist = float("inf")
    best_val_objective = float("inf")

    if args.resume and args.resume.exists():
        chk = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(chk["model"])
        if "optimizer" in chk:
            optimizer.load_state_dict(chk["optimizer"])
        if chk.get("customer_count") == customer_count:
            start_epoch = chk.get("epoch", 0) + 1
            prev_val = chk.get("val_distance", float("inf"))
            best_val_dist = float("inf") if prev_val == 0.0 else float(prev_val)
            best_val_objective = float(chk.get("val_objective", float("inf")))

    val_split = generate_evaluation_split(
        instances=args.val_size,
        dynamic_rates=DEFAULT_DYNAMIC_RATES,
        customer_count=customer_count,
        vehicle_count=vehicle_count,
        seed=args.seed + 9999,
        benchmark="synthetic",
    )
    baseline_dataset = merge_datasets(list(val_split.values()))
    set_seed(args.seed)

    baseline = RolloutBaseline(model, device=device, vehicle_count=vehicle_count)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        model.greedy = False
        model.vehicle_greedy = False
        epoch_start = time.perf_counter()
        total_loss = 0.0

        for step in range(1, steps_per_epoch + 1):
            rate = float(DEFAULT_DYNAMIC_RATES[step % len(DEFAULT_DYNAMIC_RATES)])
            data = generate_dataset(
                batch_size=batch_size,
                customer_count=customer_count,
                vehicle_count=vehicle_count,
                dynamic_rate=rate,
                benchmark="synthetic",
            )

            with torch.no_grad():
                baseline_returns = baseline.eval(data)

            optimizer.zero_grad()
            if serial_rollouts and args.rollouts > 1:
                step_loss = 0.0
                for _ in range(args.rollouts):
                    env = DCVRPEnvironment(
                        data,
                        nodes=data.nodes.to(device),
                        pending_cost=DEFAULT_PENALTY,
                        segment_count=DEFAULT_DECISION_INTERVALS,
                    )
                    _, log_probabilities, rewards = model(env)
                    log_prob = torch.stack(log_probabilities).sum(0)
                    policy_returns = torch.stack(rewards).sum(0)
                    advantage = (policy_returns - baseline_returns).detach()
                    adv_scale = advantage.std().clamp_min(1.0)
                    scaled_advantage = advantage / adv_scale
                    rollout_loss = -(log_prob * scaled_advantage).mean() / float(
                        args.rollouts
                    )
                    rollout_loss.backward()
                    step_loss += rollout_loss.item()
                    del env, log_probabilities, rewards, log_prob, policy_returns, advantage, scaled_advantage, rollout_loss
            else:
                rollout_data = repeat_rollout_batch(data, args.rollouts)
                env = DCVRPEnvironment(
                    rollout_data,
                    nodes=rollout_data.nodes.to(device),
                    pending_cost=DEFAULT_PENALTY,
                    segment_count=DEFAULT_DECISION_INTERVALS,
                )
                _, log_probabilities, rewards = model(env)
                log_prob = torch.stack(log_probabilities).sum(0)
                policy_returns = torch.stack(rewards).sum(0)
                repeated_baseline = baseline_returns.repeat_interleave(
                    args.rollouts, dim=0
                )
                advantage = (policy_returns - repeated_baseline).detach()
                adv_scale = advantage.std().clamp_min(1.0)
                scaled_advantage = advantage / adv_scale
                rollout_loss = -(log_prob * scaled_advantage).mean()
                rollout_loss.backward()
                step_loss = rollout_loss.item()
                del env, rollout_data, log_probabilities, rewards, log_prob, policy_returns, advantage, scaled_advantage, rollout_loss

            clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            total_loss += step_loss
            if step == 1 or step % 50 == 0 or step == steps_per_epoch:
                print(
                    f"         step {step}/{steps_per_epoch} "
                    f"loss {step_loss:.4f}",
                    flush=True,
                )
            del data, baseline_returns
            if step % 25 == 0 and device.type == "cuda":
                torch.cuda.empty_cache()

        epoch_time = time.perf_counter() - epoch_start
        avg_loss = total_loss / steps_per_epoch

        baseline_updated = baseline.validate_and_update(
            model, baseline_dataset, alpha=0.05
        )

        val_dists = []
        val_qoss = []
        with torch.no_grad():
            eval_sel = IndependentSelector(vehicle_count=vehicle_count)
            model_eval = AttentionLearner(
                eval_sel, tanh_exploration=DEFAULT_TANH_CLIP
            ).to(device)
            model_eval.load_state_dict(model.state_dict())
            model_eval.eval()
            model_eval.greedy = True
            model_eval.vehicle_greedy = True

            for _, v_data in val_split.items():
                env_val = DCVRPEnvironment(
                    v_data,
                    nodes=v_data.nodes.to(device),
                    pending_cost=0.0,
                    segment_count=DEFAULT_DECISION_INTERVALS,
                )
                model_eval(env_val)
                val_dists.append(env_val.route_distance().mean().item())
                val_qoss.append(env_val.qos().mean().item() * 100.0)

        mean_val_dist = float(np.mean(val_dists))
        mean_val_qos = float(np.mean(val_qoss))
        mean_val_unserved = customer_count * (1.0 - mean_val_qos / 100.0)
        mean_val_objective = mean_val_dist + DEFAULT_PENALTY * mean_val_unserved

        update_tag = " [Baseline Updated]" if baseline_updated else ""
        rate_str = " ".join(
            f"{float(rate):.2f}:{dist:.2f}"
            for rate, dist in zip(val_split.keys(), val_dists)
        )
        qos_str = " ".join(
            f"{float(rate):.2f}:{qos:.1f}%"
            for rate, qos in zip(val_split.keys(), val_qoss)
        )
        print(
            f"Epoch {epoch:3d}/{args.epochs} | Loss: {avg_loss:8.4f} | "
            f"Val Dist: {mean_val_dist:6.2f} | Val QoS: {mean_val_qos:5.1f}% | "
            f"Val Obj: {mean_val_objective:6.2f} | Time: {epoch_time:5.1f}s{update_tag}",
            flush=True,
        )
        print(f"         val-by-phi {rate_str} | qos {qos_str}", flush=True)

        checkpoint_dict = {
            "epoch": epoch,
            "customer_count": customer_count,
            "vehicle_count": vehicle_count,
            "method": "DVNDA",
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "val_distance": float(mean_val_dist),
            "val_qos": float(mean_val_qos),
            "val_objective": float(mean_val_objective),
            "parameter_count": int(sum(p.numel() for p in model.parameters())),
            "seed": int(args.seed),
        }
        torch.save(checkpoint_dict, last_checkpoint_path)

        publish = {
            key: value for key, value in checkpoint_dict.items() if key != "optimizer"
        }
        if mean_val_objective < best_val_objective:
            best_val_objective = mean_val_objective
            best_val_dist = mean_val_dist
            torch.save(publish, checkpoint_path)
            print(
                f"         [Saved Best -> {checkpoint_path} "
                f"(obj={best_val_objective:.2f}, dist={best_val_dist:.2f})]",
                flush=True,
            )

        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\nTraining completed. Best checkpoint: {checkpoint_path}")
    print(
        f"Best validation objective: {best_val_objective:.2f}, "
        f"distance: {best_val_dist:.2f}"
    )


def main():
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
