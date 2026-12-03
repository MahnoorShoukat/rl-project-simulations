import argparse


def parse_args(description: str):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--quick", action="store_true",
                   help="fewer seeds and episodes (smoke test, ~1 minute)")
    p.add_argument("--no-parallel", action="store_true",
                   help="run seeds one after another instead of in parallel")
    a = p.parse_args()
    return dict(quick=a.quick, parallel=not a.no_parallel)


def fmt(mean, std=None, digits=0):
    if mean is None:
        return "not reached"
    if std is None:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"
