"""Run each mask in its own process and inspect the final lowered Taichi kernel."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def inspect(arch, mask):
    with tempfile.TemporaryFile() as stream:
        script = Path(__file__).with_name("geometry_precision_caps.py")
        run = subprocess.run(
            [sys.executable, str(script), arch, mask, "--ir"],
            env={**os.environ, "TI_LOG_LEVEL": "info"},
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        stream.seek(0)
        log = stream.read().decode(errors="replace")
    if run.returncode:
        raise RuntimeError(log[-1600:])
    record = json.loads(next(s for s in reversed(log.splitlines()) if s.startswith('{"arch"')))
    final = log.rsplit("kernel {", 1)[1]
    record["double_ops"] = len(re.findall(r"<f64>.*? = ", final))
    # Exclude ordinary pointer/stride arithmetic. Look for integer
    # determinants and integer quotient operations on the data path.
    record["integer_ops"] = len(re.findall(r"<i64>.*? = .*?(?:mul|sub|add|abs|\*|\+| - )", final))
    assert bool(record["double_ops"]) == bool(record["policy"] & 2), record
    assert bool(record["integer_ops"]) == bool(record["policy"] & 1), record
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = {}
    for arch in ("cpu", "cuda", "vulkan"):
        for mask in ("both", "fp", "int", "none"):
            key = arch + "-" + mask
            data[key] = inspect(arch, mask)
            print(key, data[key], flush=True)
            args.output.write_text(json.dumps(data, indent=1) + "\n")
