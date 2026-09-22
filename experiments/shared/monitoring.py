"""Objective monitoring and structured event records shared by the runners."""

import json
from pathlib import Path

import jax.numpy as jnp


def objective_value(returns, log_evidence, alpha: float):
    """Compute the entropy-free monitoring objective, including its alpha-one limit."""
    return jnp.mean(returns) if alpha == 1.0 else log_evidence / ((alpha - 1.0) / alpha)


def record_event(directory: Path, event: str, epoch: int, values: dict) -> None:
    """Append a finite, serializable event to the local monitoring stream."""
    with (directory / "events.jsonl").open("a") as stream:
        stream.write(json.dumps({"event": event, "epoch": epoch, **values}, allow_nan=False) + "\n")
