"""Engine parameters shared by benchmark runners and spawned workers."""
import os

from pcg.engine.config import DEFAULT_PARAMS


def benchmark_params(variable: str = "BENCH_PARAM_OVERRIDES") -> dict:
    """Read comma-separated key=value overrides in the calling process."""
    params = dict(DEFAULT_PARAMS)
    for item in (s for s in os.environ.get(variable, "").split(",") if s.strip()):
        k, _, v = item.partition("=")
        k, v = k.strip(), v.strip()
        if not k:
            continue
        if v.lower() in ("true", "false"):
            params[k] = v.lower() == "true"
        else:
            try:
                params[k] = float(v)
            except ValueError:
                params[k] = v
    return params
