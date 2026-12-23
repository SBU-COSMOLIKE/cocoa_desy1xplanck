"""The joint refinement of the non-Limber cap and the integration level (desy1xplanck).

When the MCMC non-Limber setting of the 6x2pt example is refined, does the
error come from the cap (with its early exits) or from the integration
level? The study lives in the shared module
external_modules/code/cosmolike_core/shared_test_units/nonlimber_checks.py:
its docstring explains the settings, the rows and the records. This driver
gives the project's inputs: the real-space 6x2pt blocks (the N-models
example, EXAMPLE_EVALUATE2.yaml, is the 6x2pt likelihood); the boundary
points follow the shared rule (edge_points).

In a test run the driver reads the run's working copy of
EXAMPLE_EVALUATE2.yaml (COCOA_TEST_YAMLS), with the settings Stage 2 wrote
into it; run alone, it reads tests/baseline_yamls/EXAMPLE_EVALUATE2.yaml.
The study needs FKEM galaxy clustering below the cap (adopt_limber_gg 0,
nonlimber_lowrank_gg 0). The selected galaxy-shear projection
(adopt_limber_gs) decides whether galaxy-galaxy lensing also uses the cap:
only the non-Limber blocks are scored one by one.

The cap ladder follows the selected cap lmax_nonlimber:
  - below 400: reference cap 400, detail caps 400, 500 and 600;
  - 400 to 799: reference cap 800, detail caps 800, 900 and 1000;
  - 800 or more: the study stops, since no higher reference is verified.

Outputs in --output-dir (default
projects/desy1xplanck/chains/nonlimber_joint_refinement/):
nonlimber_cap_reference.json, .npz (detail vectors) and .txt (the
tables). The level-7 vectors go to the reference store.

Run from the Cocoa/ folder with start_cocoa.sh sourced:

    OMP_NUM_THREADS=5 python \\
        projects/desy1xplanck/tests/data_vector/nonlimber_joint_refinement.py --dry-run
    OMP_NUM_THREADS=5 mpirun -n 2 --bind-to none python -m mpi4py \\
        projects/desy1xplanck/tests/data_vector/nonlimber_joint_refinement.py --mpi

--dry-run runs the configuration, initialization and A/B/A checks, times
one evaluation of every setting, prints the plan and writes nothing.
"""

import os

# OpenMP and BLAS read these when the compiled libraries load, so they are
# set before numpy, Cobaya or cosmolike is imported. Cobaya's own MPI stays
# off: with --mpi the study splits the points.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["COBAYA_NOMPI"] = "1"

import sys

# The tests folder is not a package; put it on the import path so the
# project's harness (tests/cocoa_test_utils.py) imports from any folder.
TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TESTS_DIR)
sys.path.insert(0, os.path.join(os.path.dirname(TESTS_DIR), "interface"))
import cocoa_test_utils as u

from shared_test_units.nonlimber_checks import JointRefinement, main, selected_split
from shared_test_units.survey_points_and_blocks import CMB_BLOCKS


# Stage 2 selects the galaxy-shear projection in the working YAML.
study = JointRefinement(
    project="desy1xplanck",
    probe="6x2pt",
    space="real",
    sizes_getter="compute_data_vector_3x2pt_real_sizes",
    blocks=CMB_BLOCKS,
    split=("gs", "gg"),
    split_loader=selected_split,
    adaptive_caps=True,
    projection={
        "nonlimber_lowrank_gg": 0,
        "adopt_limber_gg": 0,
    },
    notes=(
        "Only the selected non-Limber blocks respond to cap changes.",
    ),
)


if "__main__" == __name__:
    sys.exit(main(u=u, study=study, script=__file__))
