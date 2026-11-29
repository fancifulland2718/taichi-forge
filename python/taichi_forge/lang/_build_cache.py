"""Cold build identities, independent of artifact storage and compile purpose.

Only immutable input digests cross this boundary. A frontend/producer may use
different stages without retaining Python owners, IR, or resource lifetimes.
There is deliberately no lookup on the ordinary JIT invocation path.
"""

from dataclasses import dataclass
import hashlib
import json

from taichi_forge_build._digests import file_digest, unchanged_file_digest


def value_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=True).encode("utf8")).hexdigest()


@dataclass(frozen=True)
class BuildIdentity:
    stage: str
    policy: int
    inputs: tuple

    @classmethod
    def create(cls, stage, policy, inputs):
        return cls(stage, policy, tuple(sorted(inputs.items())))

    @property
    def key(self):
        return value_digest((self.stage, self.policy, self.inputs))
