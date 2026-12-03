"""Ownership map: which server holds which key range (C1, C2)."""


from dataclasses import dataclass
from parameter_server.exceptions import InvalidArgument
from parameter_server.models.keys import (
    MAX_UINT64,
    KeyList,
    KeyRange,
    KeySpec,
)

KEY_SPACE_END = MAX_UINT64 + 1


@dataclass(frozen=True)
class OwnershipEntry:
    """One range with its primary server. replicas is filled but unused (Part F not attempted)."""

    key_range: KeyRange
    primary: int
    replicas: tuple[int, ...] = ()

    def __post_init__(self):
        """Check node ids are valid and distinct."""

        if self.primary < 0:
            raise InvalidArgument("Primary node ID must be non-negative")

        if any(replica < 0 for replica in self.replicas):
            raise InvalidArgument("Replica node IDs must be non-negative")

        if self.primary in self.replicas:
            raise InvalidArgument("Primary cannot also be a replica")

        if len(set(self.replicas)) != len(self.replicas):
            raise InvalidArgument("Replica node IDs must be unique")


@dataclass(frozen=True)
class OwnershipMap:
    """Versioned list of ranges covering the whole key space."""

    version: int
    entries: tuple[OwnershipEntry, ...]

    def __post_init__(self):
        if self.version < 0:
            raise InvalidArgument("Ownership map version must be non-negative")

        # An empty map is valid while no servers are live.
        if not self.entries:
            return

        if self.entries[0].key_range.start != 0:
            raise InvalidArgument("Ownership ranges must begin at 0")

        previous_end = None

        for entry in self.entries:
            key_range = entry.key_range

            if key_range.start > key_range.end:
                raise InvalidArgument("Invalid key range")

            if previous_end is not None and key_range.start != previous_end:
                raise InvalidArgument("Ownership ranges must be contiguous")

            previous_end = key_range.end

        if previous_end != KEY_SPACE_END:
            raise InvalidArgument("Last ownership range must end at 2^64")

    def entry_for_key(self, key: int) -> OwnershipEntry:
        """Entry whose range contains key."""

        if isinstance(key, bool) or not isinstance(key, int):
            raise InvalidArgument("Key must be an integer")

        if not 0 <= key < KEY_SPACE_END:
            raise InvalidArgument("Key is outside the uint64 key space")

        for entry in self.entries:
            if key in entry.key_range:
                return entry

        raise InvalidArgument(f"No ownership entry contains key {key}")

    def entries_for(self, keys: KeySpec) -> list[OwnershipEntry]:
        """Entries touched by keys; servers use it to check ownership."""

        if isinstance(keys, KeyRange):
            if keys.is_empty:
                return []

            return [
                entry
                for entry in self.entries
                if entry.key_range.start < keys.end
                and entry.key_range.end > keys.start
            ]

        if isinstance(keys, KeyList):
            entries = {}

            for key in keys:
                entry = self.entry_for_key(key)
                entries[entry.key_range.start] = entry

            return [entries[start] for start in sorted(entries)]

        raise InvalidArgument("Unsupported key specification")

    def owner_for_key(self, key: int) -> int:
        """Primary server of key."""

        return self.entry_for_key(key).primary