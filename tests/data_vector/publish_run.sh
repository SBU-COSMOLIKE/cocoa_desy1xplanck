#!/bin/bash
# ------------------------------------------------------------------------------
# publish_run.sh: copy the records of a finished desy1xplanck end-to-end run into
# tests/ (the developer's step after run_end_to_end.sh).
#
# Sourced, never executed, from the Cocoa/ folder after
# `source start_cocoa.sh`:
#
#   source projects/desy1xplanck/tests/data_vector/publish_run.sh RUN_FOLDER
#
# It publishes the run's records, figures and reference-store entries,
# copies the run's working yamls into tests/baseline_yamls/, and lists the
# changed files. Review them with git diff before committing.
#
# Only a finished run is published: no step was interrupted or set back to
# 0 without finishing again, and the run holds stages 0 to 7 and 9 (and 8
# with --with-fisher), with every step of stages 7 and 8. A run that
# stopped early is refused. A step that finished with a failure (a nonzero
# status in summary.txt) is refused too, unless the command names it:
#
#   source projects/desy1xplanck/tests/data_vector/publish_run.sh RUN_FOLDER \
#     --accept-failed fiducial_pytest
#
# Repeat --accept-failed, or give a comma list (a,b), for several steps;
# --accept-failed=STEP works too. A warning on stderr names the accepted
# steps. An interrupted, invalidated, passed or unknown step cannot be
# named, and a named failure never skips the file-conflict or
# current-record checks.
# ------------------------------------------------------------------------------

# sourced only: executed, the return lines would not stop it (exit does)
if [ "${BASH_SOURCE[0]}" = "${0}" ]; then
  pfail 'SOURCE (run it with source, not bash)'
  exit 1
fi

# prologue of every installation script: load Cocoa, check its flags
if [ -z "${ROOTDIR:-}" ]; then
  source start_cocoa.sh || { pfail 'ROOTDIR'; return 1; }
fi

( source "${ROOTDIR:?}/installation_scripts/flags_check.sh" ) || return 1;

# the project this script tests; change this line to port the scripts
PROJECT_DIR="projects/desy1xplanck"

# every path below is relative to Cocoa/
if [ ! -d "${PROJECT_DIR:?}/tests" ]; then
  pfail 'PROJECT_DIR (source this script from the Cocoa/ folder)'
  unset -v PROJECT_DIR
  return 1
fi

# unset_env_vars: forget the variables this script defines
unset_env_vars () {
  unset -v RUN_DIR TESTS_DIR PYTHON PROBE PUBLISH_ARGS
}

# unset_env_funcs: forget the functions this script defines
unset_env_funcs () {
  unset -f error read_options unset_env_vars unset_env_funcs
}

# unset_all: the full cleanup
unset_all () {
  unset_env_vars
  unset_env_funcs
  # PROJECT_DIR is set before unset_env_vars first runs, so it is
  # forgotten here, at the very end
  unset -v PROJECT_DIR
  unset -f unset_all
}

# error MESSAGE: fail_script_msg, then the full cleanup
error () {
  fail_script_msg "$(basename "${BASH_SOURCE[0]}")" "${1}"
  unset_all || return 1
}

# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------

unset_env_vars || return 1

# read_options ARGS: read RUN_FOLDER and any --accept-failed STEP or
# --accept-failed=STEP, in any order, into RUN_DIR and PUBLISH_ARGS. Inside
# a function, shift leaves the caller's arguments alone. No folder, a
# second folder, a missing or empty STEP, a STEP that starts with - or
# another option calls error and returns 1, so the shell that sources this
# script stays open.
read_options () {
  local value have_run=0
  RUN_DIR=""
  PUBLISH_ARGS=()
  while [ "$#" -gt 0 ]; do
    case "$1" in
      --accept-failed)
        if [ "$#" -lt 2 ]; then
          error "MISSING --accept-failed STEP"; return 1
        fi
        shift
        value="$1"
        ;;
      --accept-failed=*) value="${1#--accept-failed=}" ;;
      --*|-*) error "UNKNOWN OPTION: $1"; return 1 ;;
      *)
        if [ "$have_run" -ne 0 ]; then
          error "EXTRA RUN FOLDER: $1"; return 1
        fi
        RUN_DIR="$1"
        have_run=1
        shift
        continue
        ;;
    esac
    case "$value" in
      ""|-*) error "INVALID --accept-failed STEP: $value"; return 1 ;;
    esac
    # the Python side splits a comma list into its step names
    PUBLISH_ARGS+=(--accept-failed "$value")
    shift
  done
  if [ -z "$RUN_DIR" ]; then
    error "NO RUN FOLDER GIVEN"; return 1
  fi
}

read_options "$@" || return 1

# a run folder of run_end_to_end.sh holds tests/ (the records) and yamls/
if [ ! -d "${RUN_DIR:?}/tests" ]; then
  error "NOT A RUN FOLDER: ${RUN_DIR}"
  return 1
fi

if [ ! -d "${RUN_DIR:?}/yamls" ]; then
  error "NO WORKING YAMLS: ${RUN_DIR}/yamls"
  return 1
fi

TESTS_DIR="${PROJECT_DIR:?}/tests"

PYTHON="${ROOTDIR:?}/.local/bin/python"

# accuracy_run.py publish runs the completion, current-record and
# file-conflict checks before any copy. ${PUBLISH_ARGS[@]+"${PUBLISH_ARGS[@]}"}
# passes the --accept-failed flags, or nothing when there are none; a plain
# "${PUBLISH_ARGS[@]}" of an empty array stops a shell with set -u under
# the bash 3.2 of macOS.
# Raw paired timing files stay in the run folder.
"${PYTHON:?}" "${TESTS_DIR:?}/data_vector/accuracy_run.py" publish \
  --run "${RUN_DIR:?}" "${PUBLISH_ARGS[@]+"${PUBLISH_ARGS[@]}"}" \
  || { error "PUBLISH ${RUN_DIR}"; return 1; }

# git status --short lists the changed files, one per line
git -C "${PROJECT_DIR:?}" status --short tests \
  || { error "GIT STATUS ${TESTS_DIR}"; return 1; }

echo "REVIEW WITH: git -C ${PROJECT_DIR} diff -- tests"

unset_all
