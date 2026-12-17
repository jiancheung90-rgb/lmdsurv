"""Clinical curation and PET/CT preprocessing for LMD-Surv."""
import multiprocessing as mp


def worker_context() -> mp.context.BaseContext:
    """Use forkserver where available and spawn on platforms such as Windows."""
    method = "forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn"
    return mp.get_context(method)
