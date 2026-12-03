"""Seeded workload generation: target weights, key sampling, delays and gradients."""

from itertools import accumulate
import math
import random

from parameter_server.harness.config import ExperimentConfig
from parameter_server.models.keys import KeyList, KeyRange, KeySpec
from parameter_server.models.values import Values


def fixed_gradient(worker_id: int, t: int, key: int, j: int) -> float:
    """Deterministic gradient for gradient.type == "fixed". Dyadic, so float sums are exact."""

    return ((worker_id * 31 + t * 17 + key * 7 + j * 3) % 16 + 1) / 16


class WorkloadGenerator:
    """Generates keys, target weights, compute delays and gradients for the workers."""

    def __init__(self, config: ExperimentConfig):
        """Draw w*, the Zipf distribution and the set of stragglers from the seed."""

        self.config = config
        m = config.model
        a = config.access
        seed = config.seed

        # Target weights w*, flat: num_keys * value_width.
        rng = random.Random(f"{seed}:target")
        self.w_star = [
            rng.gauss(m.target.mean, m.target.std)
            for _ in range(m.num_keys * m.value_width)
        ]

        # Zipf cumulative weights over ranks 1..N, and the rank -> key scatter permutation.
        if a.mode == "sparse":
            self._cum = list(
                accumulate(1.0 / k**a.zipf_s for k in range(1, m.num_keys + 1))
            )
            self._perm = list(range(m.num_keys))
            if a.scatter:
                random.Random(f"{seed}:scatter").shuffle(self._perm)

        # Fixed set of straggler workers.
        w = config.workers
        n_slow = round(w.stragglers.fraction * w.count)
        self.stragglers = set(
            random.Random(f"{seed}:stragglers").sample(range(1, w.count + 1), n_slow)
        )

        self._delay_rng: dict[int, random.Random] = {}
        self._noise_rng: dict[int, random.Random] = {}

    def worker_rng(self, worker_id: int) -> random.Random:
        """Key-sampling stream of one worker. Used for nothing else, so the oracle can replay it."""

        return random.Random(f"{self.config.seed}:keys:{worker_id}")

    def sample_keys(self, rng: random.Random) -> KeySpec:
        """Next iteration's keys: a random dense range, or distinct Zipf-distributed keys, sorted."""

        a = self.config.access
        n = self.config.model.num_keys
        if a.mode == "dense":
            size = min(a.range_size, n)
            start = rng.randrange(n - size + 1)
            return KeyRange(start, start + size)

        want = min(a.keys_per_iter, n)
        chosen: set[int] = set()
        while len(chosen) < want:
            ranks = rng.choices(range(n), cum_weights=self._cum, k=want - len(chosen))
            chosen.update(self._perm[r] for r in ranks)
        return KeyList(tuple(sorted(chosen)))

    def sample_compute_delay_s(self, worker_id: int, rng=None) -> float:
        # rng is unused: delays come from their own per-worker stream (see module note on replay).
        c = self.config.workers.compute_ms
        if c.dist == "constant":
            ms = c.median
        else:
            if worker_id not in self._delay_rng:
                self._delay_rng[worker_id] = random.Random(
                    f"{self.config.seed}:delay:{worker_id}"
                )
            ms = self._delay_rng[worker_id].lognormvariate(math.log(c.median), c.sigma)
        if worker_id in self.stragglers:
            ms *= self.config.workers.stragglers.slowdown
        return ms / 1000.0

    def compute_gradients(
        self, worker_id: int, t: int, W: Values, rng=None
    ) -> list[float]:
        # rng is unused: noise comes from its own per-worker stream.
        width = W.width
        if self.config.gradient.type == "fixed":
            return [
                fixed_gradient(worker_id, t, k, j) for k in W.keys for j in range(width)
            ]

        std = self.config.gradient.noise_std
        if std > 0 and worker_id not in self._noise_rng:
            self._noise_rng[worker_id] = random.Random(
                f"{self.config.seed}:noise:{worker_id}"
            )
        noise = self._noise_rng.get(worker_id)
        G = []
        for i, k in enumerate(W.keys):
            for j in range(width):
                g = W.data[i * width + j] - self.w_star[k * width + j]
                if std > 0:
                    g += noise.gauss(0.0, std)
                G.append(g)
        return G
