#!/bin/bash
# Run-local LCDM Fisher references for the observed probe combinations.
# Sourced in stage 1 by run_numerical_accuracy.sh, with --with-fisher.
# For each probe label, fisher_prepare_<label> (survey_reporting.py fisher of
# shared_test_units/) writes the label's case of accuracy_run.py as a
# benchmark yaml, RUN/survey_fisher/<label>_benchmark.yaml; then
# fisher_summary_lcdm_<label> computes its Fisher matrix into
# RUN/survey_fisher/<label>/fom_summary/. The survey draws keep their joint
# Fisher fit and point bank beside it, in
# RUN/survey_fisher/<label>/point_reference/, which no step here moves.
#
# run_fisher_step (shared_test_units/fisher_resume.sh of cosmolike_core):
#   - complete output with a failed 1% FoM verdict: the step warns and
#     stays unfinished, so the run ends with status 1; a resume reuses
#     this output and does not compute it again;
#   - any other failure ends the run;
#   - on resume, archive_incomplete_step first moves the folder of any
#     other unfinished step to RUN/incomplete/<step>_<YYYYMMDDTHHMMSS>.

source "${CORE_DIR:?}/shared_test_units/archive_incomplete_step.sh" || return 1
source "${CORE_DIR:?}/shared_test_units/fisher_resume.sh" || return 1

if [ "${WITH_FISHER:?}" = 1 ]; then
  # the run folder as an absolute path, with symbolic links resolved
  # (pwd -P); $(...) runs the cd in a subshell, so this shell stays in
  # Cocoa/
  RUN_ABS="$(cd "${RUN_DIR:?}" && pwd -P)" || return 1
  for LABEL in shear shear_tatt 3x2pt 3x2pt_tatt 6x2pt 6x2pt_tatt; do
    CONFIG="${RUN_ABS:?}/survey_fisher/${LABEL}_benchmark.yaml"
    OUTPUT="${RUN_ABS:?}/survey_fisher/${LABEL}/fom_summary"
    # ${LABEL%_tatt}: LABEL without a trailing _tatt (% removes the
    # shortest matching ending); a label without it stays as it is:
    #   shear_tatt -> shear     6x2pt_tatt -> 6x2pt     3x2pt -> 3x2pt
    PROBE="${LABEL%_tatt}"
    run_step "fisher_prepare_${LABEL}" 1 \
      "${CORE_DIR:?}/shared_test_units/survey_reporting.py" fisher \
      --project "${PROJECT_DIR:?}" \
      --case "${LABEL}" \
      --output "${CONFIG}" \
      || { error "STEP FAILED: fisher_prepare_${LABEL}"; return 1; }
    run_fisher_step "fisher_summary_lcdm_${LABEL}" "${OUTPUT}" contours "${RANKS:?}" \
      "${DATA_VECTOR_DIR:?}/survey_fisher_planck.py" \
      --mpi \
      --configuration "${CONFIG}" \
      --output "${OUTPUT}" \
      --probe "${PROBE}" \
      || return 1
  done
fi
unset -v LABEL CONFIG OUTPUT PROBE
unset -v RUN_ABS
