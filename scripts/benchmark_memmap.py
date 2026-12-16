"""Time one mapped NPY acquisition and prepare its standard screening archives.

The CLI runs in a CPU allocation with RTN_EXPERIMENT_ID and RTN_SUBMITTED_COMMIT
from submission. Controllers that already track the process can call measure.
"""

from pathlib import Path
import sys

from rtn.runtime import configure_native_environment

if __name__ == "__main__":
    configure_native_environment()

from codes.modular.cluster import JobParser
from codes.modular.mapped_screening import measure as measure, screen


def main(argv=None):
    parser = JobParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="Fresh directory under RESULTS_ROOT")
    parser.add_argument("--sensor", choices=("c4", "c5"), required=True)
    parser.add_argument("--origin", nargs=2, type=int, metavar=("Y", "X"))
    parser.add_argument("--workers", type=int, help="Defaults to the effective CPU grant")
    args = parser.parse_args(argv)
    screen(args.source, args.sensor, args.output, workers=args.workers, origin=args.origin)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(f"Mapped benchmark failed ({type(exc).__name__}). Check the private run receipt.")
