"""Key specifications for dense ranges and sparse key lists (Part A1 & Section 5.2).
Also contains Part D key caching - not fully implemented yet, but the signature() methods are in place for future use.
"""

from abc import ABC, abstractmethod # Abstract base class for KeySpec
from dataclasses import dataclass # For defining KeySpec data classes
import hashlib # For hashing key specifications
from typing import Iterable

from parameter_server.exceptions import InvalidArgument

MAX_UINT64 = (1 << 64) - 1

def validate_uint64(k: int, *, allow_upper_bound: bool = False) -> None:
    """Validate that `k` is an integer within uint64 bounds [0, 2^64 - 1].

    Args:
        k: The integer key or bound to validate.
        allow_upper_bound: If True, allows k == 2^64 for the exclusive `end`
            of a half-open KeyRange [begin, end).

    Raises:
        ParameterServerError: If `k` is a boolean, not an int, negative,
            or exceeds the 64-bit unsigned limit.
    """
    if isinstance(k, bool) or not isinstance(k, int):
        raise InvalidArgument(
            f"Key must be an integer, got {type(k).__name__} ({k!r})"
        )
    limit = (MAX_UINT64 + 1) if allow_upper_bound else MAX_UINT64
    if not (0 <= k <= limit):
        raise InvalidArgument(
            f"Key {k} is out of uint64 bounds [0, {limit}]"
        )
    
class KeySpec(ABC):
    """Abstract base class for key specifications."""
    
    @abstractmethod
    def __len__(self) -> int:
        """Return the number of key entries in this specification."""

    @abstractmethod
    def to_keys(self) -> list[int]:
        """Materialize the sequence of 64-bit integer keys."""

    @abstractmethod
    def __iter__(self) -> Iterable[int]:
        """Iterate over the 64-bit keys without unnecessary list copies."""

    @abstractmethod
    def signature(self) -> str:
        """Return a compact, deterministic signature for Part D key caching."""

    @property
    def is_empty(self) -> bool:
        """Return True if this specification targets zero keys."""
        return len(self) == 0

    @property
    def size(self) -> int:
        """Return the number of keys as a 64-bit unsigned integer."""
        return len(self)

@dataclass(frozen=True)
class KeyRange(KeySpec):
    """Contiguous, half-open range ``[begin, end)`` -- the *dense* form of a key specification."""
    start: int
    end: int

    # Validate that start and end are within uint64 bounds and that start <= end.
    def __post_init__(self) -> None:
        validate_uint64(self.start)
        validate_uint64(self.end, allow_upper_bound=True)
        if self.start > self.end:
            raise InvalidArgument(f"Start {self.start} cannot be greater than end {self.end}. swap the bounds")

    def __len__(self) -> int:
        return self.end - self.start

    # Iterate over the range of keys without creating a new list, allowing for efficient streaming of keys.
    def __iter__(self) -> Iterable[int]:
        return iter(range(self.start, self.end))

    def __contains__(self, key: object) -> bool:
        return isinstance(key, int) and self.start <= key < self.end

    def to_keys(self) -> list[int]:
        return list(range(self.start, self.end))

    def signature(self) -> str:
        """For Part D caching, return a compact signature string for this range."""
        return f"R:{self.start}:{self.end}"

    @property
    def size(self) -> int:
        """Return the size of the range as a 64-bit unsigned integer."""
        return self.end - self.start


@dataclass(frozen=True)
class KeyList(KeySpec):
    """Explicit list of keys -- the *sparse* form."""
    keys: tuple[int, ...] = () # Store keys as a tuple for immutability and hashability 

    # Validate that all keys are within uint64 bounds and store them as a tuple.
    def __post_init__(self) -> None:
        keys = self.keys

        if isinstance(keys, (str, bytes)):
            raise InvalidArgument(
                "KeyList expects a sequence of integers, not string/bytes"
            )

        try:
            key_tuple = tuple(keys)
        except TypeError as exc:
            raise InvalidArgument(
                f"KeyList requires an iterable of ints: {exc}"
            ) from exc

        for key in key_tuple:
            validate_uint64(key)

        object.__setattr__(self, "keys", key_tuple)     

    # Return the number of keys in the list.       
    def __len__(self) -> int:
        return len(self.keys)

    # Iterate over the keys without creating a new list, allowing for efficient streaming of keys.
    def __iter__(self) -> Iterable[int]:
        return iter(self.keys)

    # Return True if the key is in the list, False otherwise.
    def __contains__(self, key: object) -> bool:
        return key in self.keys

    # Return a list of keys for compatibility with APIs that expect a list.
    def to_keys(self) -> list[int]:
        return list(self.keys)

    # Return a sorted list of unique keys, useful for shard routing in Part C1.
    def unique_sorted(self) -> list[int]:
        """Return sorted unique keys (useful for shard routing in Part C1)."""
        return sorted(set(self.keys))

    @classmethod
    def deduplicated(cls, keys: Iterable[int]) -> "KeyList": # Return a new KeyList with unique keys, sorted for deterministic ordering.
        return cls(tuple(sorted(set(keys))))

    # Compute a 64-bit BLAKE2b digest over the key sequence for Part D key caching.
    def signature(self) -> str:
        """Compute a 64-bit BLAKE2b digest over the key sequence for Part D key caching."""
        hasher = hashlib.blake2b(digest_size=8)
        for k in self.keys:
            hasher.update(k.to_bytes(8, byteorder="little", signed=False))
        return f"L:{len(self.keys)}:{hasher.hexdigest()}"
    