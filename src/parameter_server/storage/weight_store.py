# Manages the core vector of 64-bit floats per key, lazily initializes absent keys, 
# and performs atomic updates under a reentrant lock. It aggregates gradients by key 
# first to safely handle duplicate keys in sparse lists.