"""
Tests for the MPI version of the unbinned image-deconvolution interface.

mpi4py is optional, so most tests stand in for MPI with threads: each thread
is one "process", and ``ThreadComm`` implements the few collective calls the
interface makes with a barrier.  That runs the real collective code paths,
including the order of the calls.  A missing or extra collective call shows
up as a barrier timeout instead of a hang.

``test_real_mpi_matches_serial`` uses mpi4py itself and runs only under
mpiexec with more than one process::

    mpiexec -n 3 python -m pytest tests/interfaces/test_unbinned_image_data_interface_mpi.py
"""

import threading

import numpy as np
import pytest
from astropy import units as u
from astropy.time import Time
from yayc import Configurator

from cosipy.image_deconvolution import (
    AllSkyImageModel,
    DataInterfaceCollection,
    RichardsonLucyAdvanced,
)
from cosipy.interfaces.unbinned_image_data_interface_mono import (
    UnbinnedImageDataInterfaceMono,
)
from cosipy.interfaces.unbinned_image_data_interface_mpi import (
    UnbinnedImageDataInterfaceMonoMPI,
    block_bounds,
    event_block,
)

from .test_unbinned_image_data_interface_mono import (
    ENERGY,
    ENERGY_EDGES,
    NPIX,
    NSIDE,
    FakeEvents,
    FakeIRF,
    make_events,
    make_history,
    make_interface,
)

N_EVENTS = 200
BKG_TOTAL = 30.0
BARRIER_TIMEOUT_S = 60


# ----------------------------------------------------------------------
# A thread-based stand-in for an MPI communicator
# ----------------------------------------------------------------------

class _ThreadGroup:
    def __init__(self, size):
        self.size = size
        self.barrier = threading.Barrier(size, timeout=BARRIER_TIMEOUT_S)
        self.slots = [None] * size


class ThreadComm:
    """The part of the mpi4py communicator API the interface uses, over threads.

    Every rank adds the contributions in rank order, so all of them get
    bitwise-identical sums, as they would from MPI.
    """

    def __init__(self, group, rank):
        self._group = group
        self._rank = rank

    def Get_rank(self):
        return self._rank

    def Get_size(self):
        return self._group.size

    def allreduce(self, x):
        group = self._group
        group.slots[self._rank] = x
        group.barrier.wait()
        total = group.slots[0]
        for value in group.slots[1:]:
            total = total + value
        group.barrier.wait()  # nobody overwrites a slot before all have read
        return total

    def Allreduce(self, sendbuf, recvbuf):
        recvbuf[...] = self.allreduce(np.array(sendbuf, copy=True))


def run_ranks(size, fn):
    """Run ``fn(comm)`` on ``size`` threads and return (results, errors) by rank."""

    group = _ThreadGroup(size)
    results = [None] * size
    errors = [None] * size

    def target(rank):
        try:
            results[rank] = fn(ThreadComm(group, rank))
        except BaseException as e:  # noqa: BLE001 -- reported to the test
            # No barrier.abort() here: it would break ranks that are still
            # leaving a barrier they passed.  A rank left waiting for this one
            # gets a BrokenBarrierError at the barrier timeout instead.
            errors[rank] = e

    threads = [threading.Thread(target=target, args=(rank,)) for rank in range(size)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(2 * BARRIER_TIMEOUT_S)
        assert not thread.is_alive(), "a rank is stuck in a collective call"

    return results, errors


def run_ranks_ok(size, fn):
    results, errors = run_ranks(size, fn)
    for error in errors:
        if error is not None:
            raise error
    return results


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------

def make_case(n=N_EVENTS, seed=3):
    sc_history = make_history()
    events = make_events(sc_history, n=n)
    bkg_density = np.random.default_rng(seed).uniform(0.005, 0.02, n)
    return sc_history, events, bkg_density


def events_subset(events, block):
    return FakeEvents(Time(np.asarray(events.jd1)[block], np.asarray(events.jd2)[block], format="jd"))


def make_rank_interface(comm, sc_history, events, bkg_density, **kwargs):
    block = event_block(events.nevents, comm)
    return UnbinnedImageDataInterfaceMonoMPI(
        irf=FakeIRF(),
        events=events_subset(events, block),
        nside=NSIDE,
        sc_history=sc_history,
        energy=ENERGY,
        energy_edges=ENERGY_EDGES,
        background_models={"bkg": (bkg_density[block], BKG_TOTAL)},
        comm=comm,
        **kwargs,
    )


def random_model(seed=5):
    return np.random.default_rng(seed).uniform(1e-4, 1e-2, NPIX)


# ----------------------------------------------------------------------
# Block bounds
# ----------------------------------------------------------------------

@pytest.mark.parametrize("n", [0, 1, 7, 200, 201])
@pytest.mark.parametrize("size", [1, 2, 3, 8])
def test_block_bounds_partition(n, size):
    bounds = [block_bounds(n, size, rank) for rank in range(size)]

    assert bounds[0][0] == 0
    assert bounds[-1][1] == n
    for (_, stop), (start, _) in zip(bounds[:-1], bounds[1:]):
        assert stop == start  # contiguous, no gaps or overlaps

    lengths = [stop - start for start, stop in bounds]
    assert max(lengths) - min(lengths) <= 1
    assert lengths == [len(a) for a in np.array_split(np.arange(n), size)]


@pytest.mark.parametrize("size, rank", [(0, 0), (3, 3), (3, -1)])
def test_block_bounds_bad_rank_raises(size, rank):
    with pytest.raises(ValueError):
        block_bounds(10, size, rank)


# ----------------------------------------------------------------------
# One process: identical to the serial class
# ----------------------------------------------------------------------

def test_one_process_matches_serial_exactly():
    sc_history, events, bkg_density = make_case()
    serial = make_interface(sc_history, events, background_models={"bkg": (bkg_density, BKG_TOTAL)})

    (mpi,) = run_ranks_ok(1, lambda comm: make_rank_interface(comm, sc_history, events, bkg_density))

    assert mpi.n_events_global == N_EVENTS
    np.testing.assert_array_equal(mpi.response_matrix, serial.response_matrix)
    np.testing.assert_array_equal(mpi.exposure_map.contents, serial.exposure_map.contents)

    flux = random_model()
    expectation = serial.calc_expectation(flux, {"bkg": 1.3})
    ratio = serial.event / expectation
    np.testing.assert_array_equal(
        mpi.calc_T_product(ratio).contents, serial.calc_T_product(ratio).contents
    )
    assert mpi.calc_bkg_model_product("bkg", ratio) == serial.calc_bkg_model_product("bkg", ratio)
    assert mpi.calc_log_likelihood(expectation) == serial.calc_log_likelihood(expectation)


# ----------------------------------------------------------------------
# Several processes: global results match the serial class
# ----------------------------------------------------------------------

@pytest.mark.parametrize("size", [2, 3, 5])
def test_global_quantities_match_serial(size):
    sc_history, events, bkg_density = make_case()
    serial = make_interface(sc_history, events, background_models={"bkg": (bkg_density, BKG_TOTAL)})

    flux = random_model()
    norms = {"bkg": 1.3}
    serial_expectation = serial.calc_expectation(flux, norms)
    serial_ratio = serial.event / serial_expectation

    def per_rank(comm):
        interface = make_rank_interface(comm, sc_history, events, bkg_density)
        expectation = interface.calc_expectation(flux, norms)
        ratio = interface.event / expectation
        return dict(
            block=event_block(N_EVENTS, comm),
            n_events_global=interface.n_events_global,
            response=interface.response_matrix,
            exposure=np.asarray(interface.exposure_map.contents),
            expectation=np.asarray(expectation.contents),
            t_product=np.asarray(interface.calc_T_product(ratio).contents),
            bkg_product=interface.calc_bkg_model_product("bkg", ratio),
            log_likelihood=interface.calc_log_likelihood(expectation),
        )

    ranks = run_ranks_ok(size, per_rank)

    serial_expectation = np.asarray(serial_expectation.contents)
    for r in ranks:
        block = r["block"]
        assert r["n_events_global"] == N_EVENTS

        # Local: this rank's columns and per-event densities, global Lambda.
        np.testing.assert_allclose(r["response"], serial.response_matrix[:, block], rtol=1e-12)
        np.testing.assert_allclose(r["expectation"][:-1], serial_expectation[:-1][block], rtol=1e-12)
        assert r["expectation"][-1] == pytest.approx(serial_expectation[-1], rel=1e-12)

        # Global, and the same on every rank.
        np.testing.assert_allclose(r["exposure"], np.asarray(serial.exposure_map.contents), rtol=1e-12)
        np.testing.assert_allclose(
            r["t_product"], np.asarray(serial.calc_T_product(serial_ratio).contents), rtol=1e-12
        )
        assert r["bkg_product"] == pytest.approx(serial.calc_bkg_model_product("bkg", serial_ratio), rel=1e-12)
        assert r["log_likelihood"] == pytest.approx(serial.calc_log_likelihood(serial_expectation), rel=1e-12)

        for key in ("exposure", "t_product"):
            np.testing.assert_array_equal(r[key], ranks[0][key])
        for key in ("bkg_product", "log_likelihood"):
            assert r[key] == ranks[0][key]

    # The blocks cover every event exactly once.
    covered = np.concatenate([np.arange(N_EVENTS)[r["block"]] for r in ranks])
    np.testing.assert_array_equal(covered, np.arange(N_EVENTS))


def test_exposure_is_built_in_the_constructor():
    """The exposure sum is collective, so it must not wait for a first use
    that might happen on one rank only."""

    sc_history, events, bkg_density = make_case()
    interfaces = run_ranks_ok(2, lambda comm: make_rank_interface(comm, sc_history, events, bkg_density))

    for interface in interfaces:
        assert interface._exposure_map is not None


def test_precomputed_exposure_is_not_summed_again():
    sc_history, events, bkg_density = make_case()
    exposure = np.linspace(1.0, 2.0, NPIX)

    interfaces = run_ranks_ok(
        3,
        lambda comm: make_rank_interface(comm, sc_history, events, bkg_density, exposure_map=exposure),
    )

    for interface in interfaces:
        np.testing.assert_array_equal(interface._exposure_per_pixel(), exposure)


# ----------------------------------------------------------------------
# Richardson-Lucy end to end
# ----------------------------------------------------------------------

def run_rl(interface):
    model = AllSkyImageModel(NSIDE, u.Quantity(ENERGY_EDGES, u.keV))
    model[:] = 1e-3 * model.unit

    parameter = Configurator({
        "iteration_max": 5,
        "minimum_flux": {"value": 0.0, "unit": "cm-2 s-1 sr-1"},
        "acceleration": {"activate": True, "accel_factor_max": 10.0},
        "background_normalization_optimization": {
            "activate": True, "range": {"bkg": [0.01, 100.0]}
        },
    })
    algorithm = RichardsonLucyAdvanced(model, DataInterfaceCollection([interface]), None, parameter)
    algorithm.initialization()
    while not algorithm.iteration():
        pass

    return dict(
        model=np.asarray(algorithm.model.contents.value),
        bkg_norm=algorithm.dict_bkg_norm["bkg"],
        log_likelihood=np.array([float(np.sum(r["log-likelihood"])) for r in algorithm.results]),
    )


@pytest.mark.parametrize("size", [2, 3])
def test_richardson_lucy_matches_serial(size):
    """Accelerated RL with a background fit gives the serial result on every rank."""

    sc_history, events, bkg_density = make_case()
    serial = run_rl(
        make_interface(sc_history, events, background_models={"bkg": (bkg_density, BKG_TOTAL)})
    )

    ranks = run_ranks_ok(
        size, lambda comm: run_rl(make_rank_interface(comm, sc_history, events, bkg_density))
    )

    for r in ranks:
        # Identical on every rank: they all take the same steps.
        np.testing.assert_array_equal(r["model"], ranks[0]["model"])
        assert r["bkg_norm"] == ranks[0]["bkg_norm"]

        # Equal to the serial run up to the order of the floating-point sums.
        np.testing.assert_allclose(r["model"], serial["model"], rtol=1e-8)
        assert r["bkg_norm"] == pytest.approx(serial["bkg_norm"], rel=1e-8)
        np.testing.assert_allclose(r["log_likelihood"], serial["log_likelihood"], rtol=1e-10)


# ----------------------------------------------------------------------
# Failures
# ----------------------------------------------------------------------

def test_failure_on_one_rank_raises_everywhere_without_hanging():
    sc_history, events, bkg_density = make_case()
    late = FakeEvents(sc_history.tstop + np.arange(1, 4) * u.s)  # outside the history

    def per_rank(comm):
        if comm.Get_rank() == 1:
            return UnbinnedImageDataInterfaceMonoMPI(
                irf=FakeIRF(), events=late, nside=NSIDE, sc_history=sc_history,
                energy=ENERGY, energy_edges=ENERGY_EDGES, comm=comm,
            )
        return make_rank_interface(comm, sc_history, events, bkg_density)

    _, errors = run_ranks(3, per_rank)

    assert isinstance(errors[1], ValueError)
    assert "outside the spacecraft history" in str(errors[1])
    for rank in (0, 2):
        assert isinstance(errors[rank], RuntimeError)
        assert "1 other MPI process(es) failed" in str(errors[rank])


# ----------------------------------------------------------------------
# Real MPI
# ----------------------------------------------------------------------

def test_real_mpi_matches_serial():
    MPI = pytest.importorskip("mpi4py.MPI")
    comm = MPI.COMM_WORLD
    if comm.Get_size() == 1:
        pytest.skip("run under mpiexec with more than one process")

    sc_history, events, bkg_density = make_case()
    serial = run_rl(
        make_interface(sc_history, events, background_models={"bkg": (bkg_density, BKG_TOTAL)})
    )
    result = run_rl(make_rank_interface(comm, sc_history, events, bkg_density))

    np.testing.assert_allclose(result["model"], serial["model"], rtol=1e-8)
    assert result["bkg_norm"] == pytest.approx(serial["bkg_norm"], rel=1e-8)
    np.testing.assert_allclose(result["log_likelihood"], serial["log_likelihood"], rtol=1e-10)

    # Every rank reached the same model.
    models = comm.allgather(result["model"])
    for model in models[1:]:
        np.testing.assert_array_equal(model, models[0])
