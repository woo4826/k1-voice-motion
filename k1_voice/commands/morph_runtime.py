"""Warm the optional, pinned local Korean analyzer before the simulator starts its clock."""
import os
import resource
import sys
import time
from functools import lru_cache
from pathlib import Path

def peak_mib():
    divisor = 1024 ** 2 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor


def resident_mib():
    try:
        pages = int(Path("/proc/self/statm").read_text().split()[1])
        return pages * os.sysconf("SC_PAGESIZE") / 1024 ** 2
    except (OSError, ValueError, IndexError):
        return None


@lru_cache(maxsize=1)
def load():
    before = peak_mib()
    resident_before = resident_mib()
    started = time.monotonic()
    info = {"enabled": False, "source": "environment"}
    model = None
    try:
        import kiwipiepy
        import kiwipiepy_model
        if (kiwipiepy.__version__, kiwipiepy_model.__version__) != ("0.25.1", "0.25.0"):
            raise RuntimeError("Expected kiwipiepy 0.25.1 and kiwipiepy_model 0.25.0")
        model = kiwipiepy.Kiwi(num_workers=1)
        model.tokenize("준비")
        info.update(enabled=True, version=kiwipiepy.__version__, model_version=kiwipiepy_model.__version__)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        model = None
        info.update(error=f"{type(error).__name__}: {error}")
    info.update(warm_up_ms=(time.monotonic()-started)*1000,
                peak_rss_mib=peak_mib(), peak_rss_increase_mib=max(0,peak_mib()-before))
    after = resident_mib()
    if resident_before is not None and after is not None:
        info.update(resident_before_mib=resident_before, resident_after_mib=after,
                    resident_increase_mib=after-resident_before)
    return model, info
