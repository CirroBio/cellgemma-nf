"""Per-prediction seeds that survive re-sharding and ``-resume``.

A prediction's seed is derived from the run's base seed and the prediction's own id, not
from its position in a shard. That way a resumed run, or one re-sharded because
``shard_size`` changed, reproduces exactly the same generations for the predictions it
already finished.

Python's built-in ``hash()`` is salted per process (PYTHONHASHSEED), so it gives a
different answer in every task. ``zlib.crc32`` is stable across processes, machines and
Python versions, which is the only property needed here.
"""

from __future__ import annotations

import zlib

SEED_MODULUS = 2**31 - 1  # vLLM seeds must fit in a positive 32-bit range


def hash32(*parts: object) -> int:
    """Stable 32-bit hash of the parts, joined with a separator that cannot occur in ids."""
    payload = "\x00".join(str(p) for p in parts).encode("utf-8")
    return zlib.crc32(payload) & 0xFFFFFFFF


def prediction_seed(base_seed: int, prediction_id: str, replicates: int = 1) -> int:
    """Seed for one prediction.

    vLLM gives replicate j of a request the seed ``seed + j``, so consecutive predictions
    must be spaced by at least ``replicates`` or two predictions would share generations.
    Multiplying the hash by the replicate count guarantees that spacing.
    """
    return (int(base_seed) + hash32(prediction_id) * max(1, replicates)) % SEED_MODULUS
