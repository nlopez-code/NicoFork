"""
Unbinned Richardson-Lucy imaging of the 511 keV line, with the events split
over MPI processes.

This is the MPI version of Unbinned-ImageDeconvolution-Tutorial.ipynb.  Each
process holds a block of the events and its block of the response matrix, so
the matrix memory and its build time both divide by the number of processes.
See cosipy/interfaces/unbinned_image_data_interface_mpi.py for the design.

Run the notebook once first: it downloads the inputs and writes the parameter
file.  Then, from this directory::

    mpiexec -n 4 python unbinned_RL_mpi.py \\
        --events *_511_3months_unbinned_data_filtered_with_SAAcut.fits.gz ... \\
        --sc-history DC4_final_530km_3_month_with_slew_1sbins_GalacticEarth_SAA.fits \\
        --irf ResponseContinuum.area.relative.nonsparse.h5 \\
        --parfile imagedeconvolution_parfile_minimal.yml

Every process loads its own copy of the IRF (~7-11 GB).  On a cluster, run
one process per node and give each process the node's cores with
``--irf-threads`` (plus OMP_NUM_THREADS / OPENBLAS_NUM_THREADS for the matrix
products), e.g. with Open MPI::

    mpiexec -n 4 --map-by ppr:1:node --bind-to none python unbinned_RL_mpi.py ...

Only rank 0 prints and saves results.
"""

import argparse
import logging

import astropy.units as u
import numpy as np
from mpi4py import MPI

from cosipy.data_io.EmCDSUnbinnedData import (
    TimeTagEmCDSDistanceEventDataInSCFrameFromDC3Fits,
    TimeTagEmCDSEventDataInSCFrameFromArrays,
)
from cosipy.event_selection import ChainEventSelectors, DistanceSelector, EnergySelector
from cosipy.image_deconvolution import ParallelImageDeconvolution
from cosipy.image_deconvolution.data_interfaces.data_interface_collection import (
    DataInterfaceCollection,
)
from cosipy.interfaces.unbinned_image_data_interface_mpi import (
    UnbinnedImageDataInterfaceMonoMPI,
    event_block,
)
from cosipy.response.relative_irf_hist import IRFRelativeHistUnpolarized
from cosipy.spacecraftfile import SpacecraftHistory


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--events", nargs="+", required=True, help="unbinned event FITS file(s)")
    parser.add_argument("--sc-history", required=True, help="spacecraft orientation file")
    parser.add_argument("--irf", required=True, help="relative IRF .h5 file")
    parser.add_argument("--parfile", required=True, help="image-deconvolution parameter YAML")
    parser.add_argument("--nside", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=150)
    parser.add_argument("--emin", type=float, default=509.0, help="keV")
    parser.add_argument("--emax", type=float, default=513.0, help="keV")
    parser.add_argument("--line-energy", type=float, default=511.0, help="keV")
    parser.add_argument("--min-distance", type=float, default=1.0, help="cm")
    parser.add_argument("--irf-threads", type=int, default=1)
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main():
    args = parse_args()
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    logging.basicConfig(
        level=args.log_level,
        format=f"[rank {rank}] %(asctime)s %(name)s %(levelname)s: %(message)s",
    )

    energy_edges = [args.emin, args.emax]
    energy_selection = EnergySelector(energy_edges * u.keV)
    event_selection = ChainEventSelectors(
        energy_selection, DistanceSelector(min_distance=args.min_distance * u.cm)
    )

    # Every rank reads and cuts the whole event list -- it is small next to
    # the response -- and then keeps its own contiguous block.  The block is
    # taken after the cuts so that the blocks hold equal numbers of events.
    all_events = TimeTagEmCDSDistanceEventDataInSCFrameFromDC3Fits(
        args.events, selection=event_selection
    )
    block = event_block(all_events.nevents, comm)
    events = TimeTagEmCDSEventDataInSCFrameFromArrays(
        jd1=np.asarray(all_events.jd1)[block],
        jd2=np.asarray(all_events.jd2)[block],
        energy_keV=np.asarray(all_events.energy_keV)[block],
        scattered_lon_rad_sc=np.asarray(all_events.scattered_lon_rad_sc)[block],
        scattered_lat_rad_sc=np.asarray(all_events.scattered_lat_rad_sc)[block],
        scatt_angle_rad=np.asarray(all_events.scattering_angle_rad)[block],
    )
    del all_events

    sc_history = SpacecraftHistory.open(args.sc_history)

    # Only the energy cut goes to the IRF; the distance cut is already part of
    # the response.
    irf = IRFRelativeHistUnpolarized.from_h5(
        args.irf, selections=energy_selection, nthreads=args.irf_threads
    )

    # Collective: integrates the exposure map, split by pixel.
    interface = UnbinnedImageDataInterfaceMonoMPI(
        irf=irf,
        events=events,
        nside=args.nside,
        sc_history=sc_history,
        energy=args.line_energy * u.keV,
        energy_edges=energy_edges,
        name="511keV-unbinned",
        comm=comm,
    )

    # Build this rank's block of the response before timing the iterations.
    interface.response_matrix

    image_decon = ParallelImageDeconvolution(comm)  # only rank 0 saves
    image_decon.set_dataset(DataInterfaceCollection([interface]))
    image_decon.read_parameterfile(args.parfile)
    image_decon.override_parameter(
        f"model_definition:property:nside = {args.nside}",
        f"model_definition:property:energy_edges:value = {energy_edges}",
        "model_definition:property:energy_edges:unit = keV",
        f"deconvolution:parameter:iteration_max = {args.iterations}",
    )

    image_decon.initialize()
    image_decon.run_deconvolution()

    if rank == 0:
        log_likelihood = [float(np.sum(r["log-likelihood"])) for r in image_decon.results]
        print(
            f"{interface.n_events_global:,} events on {comm.Get_size()} processes, "
            f"{len(log_likelihood)} iterations, log-likelihood "
            f"{log_likelihood[0]:,.1f} -> {log_likelihood[-1]:,.1f}"
        )


if __name__ == "__main__":
    main()
