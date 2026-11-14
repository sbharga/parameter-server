# Based of pseudocode from Section 5.4 Worker Emulation

# define a wait_for_bound function wait_for_bound(t - tau - 1)
# wait_for_bound(j): if j >= 1 wait for the push of iteration j
# tau = 0 -> previous iteration; tau = inf -> never waits

# put the worker iteration loop in a run function: the loop from section 5.4 is
"""
for t in 1..T:
    K = sample_keys(access, rng_k) # sorted, unique
    wait_for_bound(t - tau - 1) # consistency: see below
    hp = client.pull(K, iteration=t)
    W = hp.wait()
    sleep(sample(compute_ms) * (slowdown if straggler else 1))
    G = (W - w_star[K]) + N(0, noise_std) # gradient_type = target_diff
    hq = client.push(K, G, iteration=t, deps=[hp])
    record(t, hp, hq)
"""