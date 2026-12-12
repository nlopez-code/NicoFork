"""
MPI version of :py:class:`UnbinnedImageDataInterfaceMono`.

The dense response matrix has shape ``(npix, n_events)`` and is what limits
the problem size.  Here it is split by event: each MPI process holds a
contiguous block of the events and only its block of columns.

Why the event axis
------------------
Each Richardson-Lucy iteration uses the response twice:

* the forward projection, one density per event, needs only the process's
  own columns, so it involves no communication;
* the backprojection, one value per pixel, is a sum over events, so the
  partial sums are added with one ``Allreduce`` of ``npix`` floats.

The background products and the log-likelihood add a few scalar
``allreduce`` calls.  Splitting by pixel instead would need an ``Allreduce``
of ``n_events`` floats at every E-step.  Building the response, the slowest
step, is independent per event, so it also scales with the number of
processes.

The algorithms need no changes.  The deconvolution algorithms and their
accelerators only combine data-space histograms elementwise, and every sum
over events goes through ``calc_T_product``, ``calc_bkg_model_product`` and
``calc_log_likelihood``.  Those return global values on every process, so
every process computes the same model update.

What each process holds
-----------------------
* Its own block of events, their per-event densities and response columns.
* The model, exposure map and background totals, which are the same on every
  process.
* The Lambda bin of each expectation holds the global expected count on every
  process.  The log-likelihood subtracts it once, after the global sum.

Usage
-----
Run every process through the same code, e.g. ``mpiexec -n 4 python
script.py``::

    from mpi4py import MPI
    from cosipy.image_deconvolution import ParallelImageDeconvolution
    from cosipy.interfaces.unbinned_image_data_interface_mpi import (
        UnbinnedImageDataInterfaceMonoMPI, event_block)

    comm = MPI.COMM_WORLD
    block = event_block(all_events.nevents, comm)
    events = TimeTagEmCDSEventDataInSCFrameFromArrays(
        jd1=np.asarray(all_events.jd1)[block], ...)

    interface = UnbinnedImageDataInterfaceMonoMPI(
        irf=irf, events=events, ..., comm=comm)

    image_decon = ParallelImageDeconvolution(comm)  # only rank 0 saves
    ...

Rules for callers:

* Calls that sum over events -- ``calc_T_product``,
  ``calc_bkg_model_product``, ``calc_log_likelihood`` and anything that
  calls them -- are collective.  Every process must make them, in the same
  order.  Calling one from rank 0 only, e.g. inside ``if rank == 0:``,
  hangs the program.
* A background model's density covers this process's events only, but its
  total must be the expected count over the whole observation.  The
  background objects in cosipy compute their total from the spacecraft
  history, so they already do this.
* Each process loads its own copy of the IRF.  With a large IRF, run one
  process per node and use the node's cores through the IRF's ``nthreads``
  and a threaded BLAS.
"""

import logging

import numpy as np

from .unbinned_image_data_interface_mono import UnbinnedImageDataInterfaceMono

try:
    from mpi4py import MPI
except ModuleNotFoundError as e:  # pragma: no cover - depends on the environment
    MPI = None
    _mpi4py_import_error = e

logger = logging.getLogger(__name__)


def _default_comm():
    if MPI is None:
        raise RuntimeError(
            "UnbinnedImageDataInterfaceMonoMPI needs mpi4py.  Install it with "
            "`pip install 'cosipy[MPI]'` or `conda install -c conda-forge "
            f"mpi4py`.  Import error: {_mpi4py_import_error}"
        )

    return MPI.COMM_WORLD


def block_bounds(n, size, rank):
    """``(start, stop)`` of block ``rank`` when ``n`` items are split into ``size`` blocks.

    The blocks are contiguous and their lengths differ by at most one, the
    longer ones first, as in :py:func:`numpy.array_split`.
    """

    if size < 1 or not 0 <= rank < size:
        raise ValueError(f"need 0 <= rank < size, got rank={rank}, size={size}")

    q, r = divmod(int(n), int(size))
    start = rank * q + min(rank, r)
    stop = start + q + (1 if rank < r else 0)

    return start, stop


def event_block(n_events, comm=None):
    """Slice of the events that this MPI process should hold.

    Apply it to the event list after every cut, so that the blocks have equal
    numbers of events.  Building the response costs about the same per event,
    so equal blocks balance the work.  Contiguous blocks of a time-sorted list
    also keep each process's spacecraft and Earth-occultation lookups short.

    Parameters
    ----------
    n_events : int
        Number of events over all processes.
    comm : mpi4py communicator, optional
        Defaults to ``MPI.COMM_WORLD``.

    Returns
    -------
    slice
    """

    comm = _default_comm() if comm is None else comm
    start, stop = block_bounds(n_events, comm.Get_size(), comm.Get_rank())

    return slice(start, stop)


class UnbinnedImageDataInterfaceMonoMPI(UnbinnedImageDataInterfaceMono):
    """
    :py:class:`UnbinnedImageDataInterfaceMono` with the events split over MPI processes.

    Takes the same arguments as the serial class, plus ``comm``.  ``events``,
    ``response_matrix`` (if given) and the background densities cover only
    this process's events.  ``exposure_map`` (if given), the background totals
    and ``event_fraction`` refer to the whole observation, as in the serial
    case.

    The constructor is collective.  It integrates the exposure map right away,
    split by pixel over the processes, so that a later first use of the map on
    one process alone cannot hang.

    Parameters
    ----------
    *args, **kwargs
        As for :py:class:`UnbinnedImageDataInterfaceMono`.
    comm : mpi4py communicator, optional
        Defaults to ``MPI.COMM_WORLD``.  Anything with ``Get_rank``,
        ``Get_size``, ``allreduce(obj)`` and ``Allreduce(sendbuf, recvbuf)``
        (summing by default, as in mpi4py) works.
    """

    def __init__(self, *args, comm=None, **kwargs):

        self._comm = _default_comm() if comm is None else comm
        self._rank = self._comm.Get_rank()
        self._size = self._comm.Get_size()

        # A process that fails on its own block (e.g. an empty block, or
        # events outside the spacecraft history) must not leave the others
        # waiting in a collective call, so every process learns whether any
        # of them failed before going on.
        error = None
        try:
            super().__init__(*args, **kwargs)
        except Exception as e:
            error = e

        n_failed = int(self._comm.allreduce(int(error is not None)))
        if error is not None:
            raise error
        if n_failed:
            raise RuntimeError(
                f"{n_failed} other MPI process(es) failed to set up their "
                "block of events.  See their error messages."
            )

        self._n_events_global = int(round(self._global_sum(float(self._n_events))))

        logger.info(
            "MPI process %d of %d holds %d of %d events (response block %.2f GB).",
            self._rank,
            self._size,
            self._n_events,
            self._n_events_global,
            self._npix * self._n_events * 8 / 1024**3,
        )

        # Collective, so it is done here, where every process is.
        self.exposure_map

    @property
    def comm(self):
        """The MPI communicator."""
        return self._comm

    @property
    def n_events_global(self):
        """Number of events over all processes."""
        return self._n_events_global

    def _global_sum(self, x):

        if np.ndim(x) == 0:
            return self._comm.allreduce(float(x))

        send = np.ascontiguousarray(x, dtype=np.float64)
        recv = np.empty_like(send)
        self._comm.Allreduce(send, recv)

        return recv

    def _exposure_pixel_range(self):
        return block_bounds(self._npix, self._size, self._rank)
