"""Exercise the DES × Planck survey run layout with a local command recorder.

The run script divides the survey's probes into MPI steps and resumes from
saved progress. This test builds an isolated Cocoa-shaped directory and uses
small local command stand-ins to inspect the requested ranks, threads and
restart behavior. It does not evaluate a cosmology.

Run from Cocoa/ with the Cocoa environment active:

    python -m pytest projects/desy1xplanck/tests/data_vector/test_run_layout.py
"""

import json
import os
from pathlib import Path
import shutil
import sys

import pytest

from shared_test_units.worker_process import run_worker


@pytest.mark.parametrize("saved_threads, failure", [
    (5, None), (15, None), (22, None), (5, "broad"), (5, "focused"),
    (5, "nan"), (5, "negative"),
])
def test_survey_layout_on_resume(
    tmp_path,  # isolated Cocoa tree whose launcher commands are recorded
    saved_threads,  # thread count in an interrupted survey run
    failure,  # an optional reference error injected at the 3x2pt step
):
    """A resumed run refreshes survey work with ten ranks of nine threads.

    A local command recorder replaces MPI, so this checks the Slurm request,
    per-step rank and thread layout, thread-dependent restart, and a second
    resume without loading the scientific model.

    Arguments:
      tmp_path      = isolated temporary Cocoa tree supplied by pytest.
      saved_threads = thread count in the interrupted run's receipts.

    Returns:
      None. Assertions check the generated logs and progress.
    """
    root = tmp_path
    scripts = root / "projects/desy1xplanck/tests/data_vector"
    scripts.mkdir(parents=True)
    source = Path(__file__).resolve().parent
    for path in source.glob("run_*.sh"):
        shutil.copyfile(path, scripts / path.name)
    shutil.copyfile(source / "run_uofa.sbatch", scripts / "run_uofa.sbatch")
    shared_path = Path("external_modules/code/cosmolike_core/shared_test_units")
    shared = root / shared_path
    shared.mkdir(parents=True)
    for name in (
        "run_options.sh",
        "publication_guard.py",
        "archive_incomplete_step.sh",
        "fisher_resume.sh",
        "run_joint_refinement.sh",
        "verify_survey_draws.sh",
        "verify_survey_threads.sh",
    ):
        shutil.copyfile(source.parents[3] / shared_path / name, shared / name)
    (shared / "worker_process.py").write_text(
        'import sys\n'
        'assert "--check-record" in sys.argv or "verify-draws" in sys.argv\n'
        'print(" ".join(sys.argv))\n'
    )
    batch = (scripts / "run_uofa.sbatch").read_text().splitlines()
    assert "#SBATCH --ntasks=18" in batch
    assert "#SBATCH --cpus-per-task=5" in batch
    assert "#SBATCH --exclusive" in batch
    assert "#SBATCH --mem=0" in batch
    assert "#SBATCH --time=18:00:00" in batch

    flags = root / "installation_scripts"
    flags.mkdir()
    (flags / "flags_check.sh").touch()
    shutil.copyfile(source.parents[3] / "installation_scripts/flags_derived.sh",
                    flags / "flags_derived.sh")
    (scripts.parent / "run_output.py").write_text("import sys\nsys.stdin.read()\n")
    (scripts / "apply_selected_settings.py").touch()
    binary = root / "bin"
    binary.mkdir()
    python = root / ".local/bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    for name, text in {
        "git": "echo revision",
        "uname": "echo Linux",
        "mpirun": 'echo "$OMP_NUM_THREADS $OMP_THREAD_LIMIT $COCOA_TEST_OMP_THREADS"',
    }.items():
        path = binary / name
        path.write_text("#!/bin/bash\n" + text + "\n")
        path.chmod(0o755)
    run = root / "resume"
    logs = run / "logs"
    logs.mkdir(parents=True)
    (run / "options.txt").write_text("1 0\n")
    (run / "yamls").mkdir()
    records = run / "tests/data_vector/survey_accuracy"
    probes = (
        "shear",
        "2x2pt",
        "3x2pt",
        "6x2pt",
    )
    for probe in probes:
        for suffix in ("", "_tatt"):
            folder = records / (probe + suffix)
            folder.mkdir(parents=True)
            receipt = folder / "thread_checks.json"
            receipt.write_text(json.dumps([{"threads": saved_threads}]))
    completed = (
        "fisher_summary_lcdm_6x2pt",
        "survey_draws",
        "projections_shear",
        "thread_checks_ordinary",
        "block_checks_ordinary",
        "paired_times_ordinary",
        "accuracy_shear",
    )
    progress = run / "progress.txt"
    with progress.open("w") as stream:
        for name in completed:
            stream.write(f"{name} 1\n")
        stream.write("accuracy_3x2pt 0\n")
    environment = dict(
        os.environ,
        PATH=str(binary) + os.pathsep + os.environ["PATH"],
        ROOTDIR=str(root),
        CONDA_PREFIX=str(root),
        SLURM_JOB_ID="test",
        SLURM_NTASKS="18",
        SLURM_CPUS_PER_TASK="5",
        SLURM_JOB_NUM_NODES="1",
        SLURM_SUBMIT_DIR=str(root),
        LAST_STAGE="9",
    )
    command = [
        "bash",
        str(scripts / "run_uofa.sbatch"),
        "--with-fisher",
        "--resume",
        str(run),
    ]
    if failure:
        # Run the actual reference test at one step in this recorded launch.
        # A broad-only issue must survive a second resume without running again.
        environment["REFERENCE_ERROR"] = failure
        environment["CHECKER"] = str(root / "check_reference.py")
        environment["CHECK_PYTHON"] = sys.executable
        environment["CHECK_CORE"] = str(source.parents[3] / shared_path.parent)
        (binary / "mpirun").write_text(
            '#!/bin/bash\n'
            'echo "$OMP_NUM_THREADS $OMP_THREAD_LIMIT $COCOA_TEST_OMP_THREADS"\n'
            'case " $* " in\n'
            '  *" scores --probe 3x2pt "*) exec "$CHECK_PYTHON" "$CHECKER" ;;\n'
            'esac\n'
        )
        (root / "check_reference.py").write_text(
            'import os, sys\n'
            'from pathlib import Path\n'
            'sys.path.insert(0, os.environ["CHECK_CORE"])\n'
            'from shared_test_units import survey_driver as sd\n'
            'error = os.environ["REFERENCE_ERROR"]\n'
            'scores = [0.0] * 50\n'
            'scores[3 if error == "focused" else 25] = '
            '{"nan": float("nan"), "negative": -0.1}.get(error, 1.0)\n'
            'details = sd._check_reference_stability("3x2pt", scores)\n'
            'run = Path(os.environ["COCOA_TEST_RUN"])\n'
            'sd.write_broad_warning(run, "accuracy_3x2pt", "accuracy", '
            'sd._reference_entries("3x2pt", details))\n'
        )

    def launch():
        result = run_worker(command, env=environment, capture_output=True, text=True)
        assert result.returncode == int(failure is not None), result.stderr
        if failure == "broad":
            assert "accuracy_3x2pt" in result.stderr
            assert "row 25" in result.stderr and "Delta chi2 1" in result.stderr
            assert "accuracy_3x2pt 1" in progress.read_text()
        return result

    launch()
    if failure in ("focused", "nan", "negative"):
        text = (logs / "accuracy_3x2pt.log").read_text()
        assert ("focused row 3" if failure == "focused" else "invalid scores") in text
        assert not (logs / "fom_shear.log").exists()
        assert "accuracy_3x2pt 1" not in progress.read_text()
        return
    for name in completed[:3]:
        assert not (logs / f"{name}.log").exists()
    assert "verify-draws" in (logs / "survey_draws_verify.log").read_text()
    for name in (
        "worker_preflight",
        "projections_3x2pt",
        "nonlimber_joint",
        "fiducial_pytest",
        "fom_shear",
    ):
        text = (logs / f"{name}.log").read_text()
        assert "-n 18 " in text and "numa:pe=5" in text and "5 5 5" in text
    for name in (
        "survey_preflight",
        "thread_checks_ordinary",
        "block_checks_ordinary",
        "paired_times_ordinary",
        "accuracy_shear",
        "accuracy_3x2pt",
        "accuracy_6x2pt_tatt",
        "accuracy_w0wa_6x2pt",
        "nmodels",
        "w0wa_native_post",
        "paired_summary",
        "survey_costs",
    ):
        text = (logs / f"{name}.log").read_text()
        assert "-n 10 " in text and "ppr:5:package:pe=9" in text, name
        assert "--bind-to core " in text, name
        assert "9 9 9" in text, name
    assert "--ranks 10 --threads 9 " in (logs / "survey_preflight.log").read_text()

    # The recorder has no Python worker to write the two w0wa files.
    # Both groups have finished by the second resume.
    for probe in ("w0wa_shear", "w0wa_6x2pt"):
        folder = records / probe
        folder.mkdir(exist_ok=True)
        (folder / "thread_checks.json").write_text(json.dumps([{"threads": 9}]))
    for receipt in records.glob("*/thread_checks.json"):
        receipt.write_text(json.dumps([{"threads": 9}]))
    launch()
    for name in (
        "worker_preflight",
        "survey_preflight",
        "accuracy_shear",
        "accuracy_3x2pt",
        "nonlimber_joint",
    ):
        text = (logs / f"{name}.log").read_text()
        expected = 2 if name in ("worker_preflight", "survey_preflight") else 1
        assert text.count("Command:") == expected
