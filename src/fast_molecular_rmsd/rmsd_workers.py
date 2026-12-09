"""Run-scoped CPU workers for independent, repeatable RMSD scoring jobs."""

from __future__ import annotations

import errno
import multiprocessing as mp
import os
import sys
import warnings
from collections.abc import Callable, Generator
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack, contextmanager
from threading import Lock
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from .rmsd import RMSDPolicy

_T = TypeVar("_T")
_RESOURCE_ERRORS = {errno.EAGAIN, errno.ENFILE, errno.EMFILE, errno.ENOMEM, errno.EPERM, errno.EACCES}


class OnlineRMSDWorkers:
    def __init__(self, workers: int, stack: ExitStack):
        self.workers = workers
        self.stack = stack
        self.pool: Executor | None = None
        self.lock = Lock()

    def run(self, score: Callable[[Executor], _T]) -> _T:
        # A pool switch must not close workers while another group is submitting candidates.
        with self.lock:
            try:
                if self.pool is None:
                    # A running accelerator or BLAS runtime can hold locks across fork.
                    method = "forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn"
                    self.pool = self.stack.enter_context(
                        ProcessPoolExecutor(self.workers, mp_context=mp.get_context(method))
                    )
                return score(self.pool)
            except (OSError, BrokenProcessPool) as error:
                resource_failure = isinstance(error, BrokenProcessPool) or error.errno in _RESOURCE_ERRORS
                if isinstance(self.pool, ThreadPoolExecutor) or not resource_failure:
                    raise
                self.stack.close()
                self.pool = self.stack.enter_context(ThreadPoolExecutor(self.workers))
                warnings.warn(
                    f"RMSD process workers unavailable ({error}); using CPU threads.", RuntimeWarning, stacklevel=3
                )
                return score(self.pool)


RMSDExecutor = Executor | OnlineRMSDWorkers


@contextmanager
def rmsd_worker_pool(
    policy: RMSDPolicy, repeats: int, *, local_ranks: int = 1
) -> Generator[OnlineRMSDWorkers | None, None, None]:
    """Reuse CPU workers for UniTS matching. Start them only when multiple candidates actually need scoring."""
    if repeats <= 1 or not policy.same_element_permutation or policy.matcher != "units-upstream":
        yield None
        return
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    workers = min(repeats, 10, cores // max(1, local_ranks))
    main_file = getattr(sys.modules["__main__"], "__file__", "")
    if workers <= 1 or mp.current_process().daemon or str(main_file).startswith("<"):
        yield None
        return
    with ExitStack() as stack:
        yield OnlineRMSDWorkers(workers, stack)
