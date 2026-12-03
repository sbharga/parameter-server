"""Quick-start: a distributed SGD training loop against a 2-server cluster.

    uv run python examples/quickstart.py

Starts two server processes, trains w towards a hidden target w* with the loop below,
and prints the distance to the target, which shrinks by |1 - lr| each iteration.
"""

import random

from parameter_server.harness.cluster import ClusterHandle

NUM_KEYS, LR = 1000, 0.1
w_star = [random.Random(0).gauss(0, 1) for _ in range(NUM_KEYS)]

cluster = ClusterHandle(servers=2, replication=0, num_keys=NUM_KEYS, width=1, lr=LR)
try:
    # ---- the training loop: where keys live is hidden by the client ----
    client = cluster.connect(worker_id=1)
    for t in range(1, 21):
        hp = client.pull((0, NUM_KEYS), iteration=t)            # dense range [0, NUM_KEYS)
        w = hp.wait().data                                      # async: wait() blocks
        grad = [wi - si for wi, si in zip(w, w_star)]           # "compute"
        client.push(hp, grad, deps=[hp], iteration=t).wait()    # same keys as the pull
        dist = sum((wi - si) ** 2 for wi, si in zip(client.pull((0, NUM_KEYS)).wait().data, w_star)) ** 0.5
        print(f"iteration {t:2d}  distance to target {dist:.6f}")
    # ---------------------------------------------------------------------
finally:
    cluster.shutdown()
