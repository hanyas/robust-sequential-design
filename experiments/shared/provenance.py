"""Capture source and dependency versions for an experiment process."""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import importlib.util
import os
import platform
import sys
from datetime import datetime
from datetime import timezone
from pathlib import Path

import jax

RUNTIME_ENVIRONMENT_VARIABLES = (
    "OMP_NUM_THREADS",
    "OMP_THREAD_LIMIT",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "TF_NUM_INTRAOP_THREADS",
    "TF_NUM_INTEROP_THREADS",
    "JAX_NUM_THREADS",
    "JAX_PLATFORMS",
    "JAX_PLATFORM_NAME",
    "JAX_CPU_ENABLE_ASYNC_DISPATCH",
    "JAX_ENABLE_X64",
    "JAX_DEFAULT_MATMUL_PRECISION",
    "XLA_FLAGS",
    "XLA_PYTHON_CLIENT_PREALLOCATE",
    "XLA_PYTHON_CLIENT_MEM_FRACTION",
    "CUDA_VISIBLE_DEVICES",
)


def capture_source_manifest() -> dict:
    """Record loaded project-module paths and their source bytes at run startup.

    The file hashes describe source on disk at capture time. They cannot recover
    an earlier source file changed after Python imported it; confirmation runs
    should launch from a frozen source snapshot. Dependency versions and device
    configuration describe the current process, not the checkpoint loader.
    """
    versions = {"python": platform.python_version()}
    for name in ("jax", "jaxlib", "flax", "optax", "distrax", "numpy"):
        module = importlib.import_module(name)
        value = getattr(module, "__version__", None)
        versions[name] = str(value if value is not None else importlib.metadata.version(name))
    devices = [
        {
            "platform": device.platform,
            "device_kind": device.device_kind,
            "id": device.id,
            "process_index": device.process_index,
        }
        for device in jax.devices()
    ]
    affinity = None
    if hasattr(os, "sched_getaffinity"):
        affinity = sorted(os.sched_getaffinity(0))
    runner = Path(__file__).resolve()
    modules = []
    namespaces = []
    for name, module in sorted(tuple(sys.modules.items())):
        if module is None:
            continue
        filename = getattr(module, "__file__", None)
        is_runner = filename is not None and Path(filename).resolve() == runner
        belongs = (
            name == "robayesed"
            or name.startswith("robayesed.")
            or (name == "experiments" or name.startswith("experiments."))
        )
        if not belongs and not is_runner:
            continue
        if filename is None:
            namespaces.append(name)
            continue
        source = Path(filename)
        if source.suffix == ".pyc":
            source = Path(importlib.util.source_from_cache(str(source)))
        if source.suffix != ".py":
            raise ValueError(f"cannot capture Python source for loaded project module {name}: {source}")
        source = source.resolve()
        contents = source.read_bytes()
        modules.append(
            {
                "module": name,
                "path": str(source),
                "sha256": hashlib.sha256(contents).hexdigest(),
                "size_bytes": len(contents),
                "is_runner": is_runner,
            }
        )
    return {
        "schema_version": 1,
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_scope": "loaded robayesed and experiments Python modules, including this runner",
        "source_hash_semantics": "source files on disk at startup; launch frozen snapshots to prevent import/file drift",
        "modules": modules,
        "namespace_packages_without_source": namespaces,
        "runtime": {
            "versions": versions,
            "python_executable": sys.executable,
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "backend": jax.default_backend(),
            "devices": devices,
            "jax_enable_x64": bool(jax.config.read("jax_enable_x64")),
            "jax_default_matmul_precision": jax.config.values["jax_default_matmul_precision"],
            "cpu_affinity": affinity,
            "environment": {name: os.environ.get(name) for name in RUNTIME_ENVIRONMENT_VARIABLES},
        },
    }
