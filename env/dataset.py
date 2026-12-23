"""DCVRP dataset and instance generators for synthetic (Table I) and Vienna (Table II) benchmarks."""

from __future__ import annotations

import os
import random
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

DEFAULT_CUSTOMER_COUNT = 20
DEFAULT_VEHICLE_COUNT = 4
DEFAULT_VEHICLE_CAPACITY = 150.0
DEFAULT_VEHICLE_SPEED = 1.0
DEFAULT_HORIZON = 480.0
DEFAULT_DECISION_INTERVALS = 10
DEFAULT_DYNAMIC_RATES = (0.10, 0.25, 0.50, 0.75)
DEFAULT_VIENNA_PATH = "data/vienna_16080.csv"
BENCHMARKS = ("synthetic", "vienna")
SCALE_VEHICLES = {20: 4, 35: 7, 50: 10}

_VIENNA_CACHE: dict[str, torch.Tensor] = {}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class DCVRPDataset(Dataset):
    def __init__(
        self,
        vehicle_count: int,
        vehicle_capacity: float,
        vehicle_speed: float,
        nodes: torch.Tensor,
        customer_mask: torch.Tensor | None = None,
    ):
        self.veh_count = vehicle_count
        self.veh_capa = vehicle_capacity
        self.veh_speed = vehicle_speed
        self.nodes = nodes
        self.cust_mask = customer_mask
        self.batch_size, self.nodes_count, _ = nodes.size()

    def __len__(self) -> int:
        return self.batch_size

    def __getitem__(self, index: int):
        if self.cust_mask is None:
            return self.nodes[index]
        return self.nodes[index], self.cust_mask[index]


def _get_vienna_coords(path: str) -> torch.Tensor:
    if path not in _VIENNA_CACHE:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Vienna coordinate file not found: {path}")
        data = np.loadtxt(path, delimiter=",", dtype=np.float32)
        tensor_data = torch.from_numpy(data)
        min_vals = tensor_data.min(dim=0, keepdim=True).values
        max_vals = tensor_data.max(dim=0, keepdim=True).values
        tensor_data = (tensor_data - min_vals) / (max_vals - min_vals + 1e-8)
        _VIENNA_CACHE[path] = tensor_data
    return _VIENNA_CACHE[path]


def _generate_coordinates(
    batch_size: int,
    num_nodes: int,
    benchmark: str = "synthetic",
    vienna_path: str = DEFAULT_VIENNA_PATH,
) -> torch.Tensor:
    mode = str(benchmark).strip().lower()
    if mode == "synthetic":
        return torch.rand(batch_size, num_nodes, 2)
    if mode == "vienna":
        coords = _get_vienna_coords(vienna_path)
        indices = torch.randint(0, len(coords), (batch_size, num_nodes))
        return coords[indices]
    raise ValueError(f"Unknown benchmark: {benchmark}. Expected one of {BENCHMARKS}.")


def _base_draws(
    batch_size: int,
    customer_count: int,
    horizon: float,
    benchmark: str = "synthetic",
    vienna_path: str = DEFAULT_VIENNA_PATH,
):
    coordinates = _generate_coordinates(
        batch_size, customer_count + 1, benchmark=benchmark, vienna_path=vienna_path
    )
    demands = torch.randint(5, 42, (batch_size, customer_count, 1)).float()
    service = torch.randint(10, 32, (batch_size, customer_count, 1)).float()
    # Homogeneous Poisson process (HPP): conditioned on n' arrivals in (0, T],
    # disclosure times are i.i.d. Uniform(0, T].
    disclosure = (1.0 - torch.rand(batch_size, customer_count, 1)) * float(horizon)
    order = torch.argsort(torch.rand(batch_size, customer_count), dim=1)
    ranks = torch.empty_like(order)
    ranks.scatter_(
        1,
        order,
        torch.arange(customer_count).view(1, -1).expand(batch_size, -1),
    )
    return coordinates, demands, service, disclosure, ranks


def _pack(
    coordinates: torch.Tensor,
    demands: torch.Tensor,
    service: torch.Tensor,
    release: torch.Tensor,
    vehicle_count: int,
    vehicle_capacity: float,
    vehicle_speed: float,
    horizon: float,
) -> DCVRPDataset:
    customers = torch.cat(
        [
            coordinates[:, 1:, :],
            demands / float(vehicle_capacity),
            service / float(horizon),
            release / float(horizon),
        ],
        dim=2,
    )
    depot = torch.zeros(coordinates.size(0), 1, 5)
    depot[:, :, :2] = coordinates[:, :1, :]
    return DCVRPDataset(
        vehicle_count,
        1.0,
        float(vehicle_speed) * float(horizon),
        torch.cat([depot, customers], dim=1),
    )


def generate_dataset(
    batch_size: int,
    dynamic_rate: float = 0.5,
    customer_count: int = DEFAULT_CUSTOMER_COUNT,
    vehicle_count: int = DEFAULT_VEHICLE_COUNT,
    vehicle_capacity: float = DEFAULT_VEHICLE_CAPACITY,
    vehicle_speed: float = DEFAULT_VEHICLE_SPEED,
    horizon: float = DEFAULT_HORIZON,
    seed: int | None = None,
    benchmark: str = "synthetic",
    vienna_path: str = DEFAULT_VIENNA_PATH,
) -> DCVRPDataset:
    if seed is not None:
        set_seed(seed)
    coordinates, demands, service, disclosure, ranks = _base_draws(
        batch_size, customer_count, horizon, benchmark=benchmark, vienna_path=vienna_path
    )
    dynamic_count = int(round(customer_count * float(dynamic_rate)))
    release = torch.where(
        (ranks < dynamic_count).unsqueeze(-1),
        disclosure,
        torch.zeros_like(disclosure),
    )
    return _pack(
        coordinates,
        demands,
        service,
        release,
        vehicle_count,
        vehicle_capacity,
        vehicle_speed,
        horizon,
    )


def generate_evaluation_split(
    instances: int = 100,
    dynamic_rates: Sequence[float] = DEFAULT_DYNAMIC_RATES,
    customer_count: int = DEFAULT_CUSTOMER_COUNT,
    vehicle_count: int = DEFAULT_VEHICLE_COUNT,
    vehicle_capacity: float = DEFAULT_VEHICLE_CAPACITY,
    vehicle_speed: float = DEFAULT_VEHICLE_SPEED,
    horizon: float = DEFAULT_HORIZON,
    seed: int = 20260821,
    benchmark: str = "synthetic",
    vienna_path: str = DEFAULT_VIENNA_PATH,
) -> dict[float, DCVRPDataset]:
    """Generate paired test datasets across dynamic rates with shared base instances."""
    set_seed(seed)
    coordinates, demands, service, disclosure, ranks = _base_draws(
        instances, customer_count, horizon, benchmark=benchmark, vienna_path=vienna_path
    )
    split = {}
    for rate in sorted(float(value) for value in dynamic_rates):
        dynamic_count = int(round(customer_count * rate))
        release = torch.where(
            (ranks < dynamic_count).unsqueeze(-1),
            disclosure,
            torch.zeros_like(disclosure),
        )
        split[rate] = _pack(
            coordinates,
            demands,
            service,
            release,
            vehicle_count,
            vehicle_capacity,
            vehicle_speed,
            horizon,
        )
    return split
