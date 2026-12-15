#!/usr/bin/env bash
# =============================================================================
# build_neo_lib.sh
#
# Build libneo_serial.so — a shared library for in-process NEO execution.
#
# Strategy
# --------
# NEO is already compiled by the GACODE build system in ${GACODE_ROOT}/neo/src/.
# We reuse those pre-built object files (which include -fPIC from the GACODE
# platform config) and compile only our thin C-binding wrapper neo_c_api.f90.
#
# Excluded objects (they call MPI primitives):
#   neo.o          — main program
#   neo_init.o     — parallel initializer (uses MPI_COMM_RANK / SIZE)
#
# We keep neo_init_serial.o so the wrapper can set i_proc/n_proc/path.
# Several other NEO files `use mpi` (neo_do, neo_neural.fann) for the module
# only — they don't actually call any MPI routines, so linking against an MPI
# wrapper is enough to satisfy any residual symbols.
#
# Prerequisites
# -------------
#   - GACODE_ROOT set and gacode already built (neo/src/*.o must exist)
#   - mpifort / mpif90 (provided by openmpi-mpifort in the pixi env)
#   - liblapack + libblas + libfftw3
#
# Usage
# -----
#   cd <this directory>
#   bash build_neo_lib.sh            # build
#   bash build_neo_lib.sh --clean    # remove build artefacts and library
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- validate environment ----------------------------------------------------
if [[ -z "${GACODE_ROOT:-}" ]]; then
    echo "ERROR: GACODE_ROOT is not set. Source your gacode_setup script first."
    exit 1
fi

NEO_SRC="${GACODE_ROOT}/neo/src"
GACODE_MOD="${GACODE_ROOT}/modules"

if [[ ! -d "${NEO_SRC}" ]]; then
    echo "ERROR: NEO source directory not found: ${NEO_SRC}"
    exit 1
fi

REQUIRED_OBJ="${NEO_SRC}/neo_run.o"
if [[ ! -f "${REQUIRED_OBJ}" ]]; then
    echo "ERROR: ${REQUIRED_OBJ} not found."
    echo "       Build GACODE first: cd \${GACODE_ROOT} && make"
    exit 1
fi

# --- optional clean ----------------------------------------------------------
if [[ "${1:-}" == "--clean" ]]; then
    echo "Cleaning build artefacts (neo_build/)..."
    rm -rf "${SCRIPT_DIR}/neo_build"
    echo "Done."
    exit 0
fi

# --- detect Fortran compiler -------------------------------------------------
# Prefer the MPI wrapper because several NEO objects `use mpi` and a few of
# the gacode shared libs (expro_comm.o) actually call mpi_bcast / mpi_comm_*
# at link time.  We force the MPI wrapper unless the user explicitly opts
# out via NEO_FC=...
#
# The wrapper must be the compiler GACODE was built with: neo_c_api.f90 reads
# GACODE's pre-built .mod files, which gfortran refuses from another version
# ("Cannot read module file ... created by a different version of GNU
# Fortran").  So unless NEO_FC is given, take the compiler from the FC line of
# GACODE's platform make.inc (e.g. mpif90-mpich-gcc15 for OSX_SONOMA, or
# FC = ${MF90} ... with MF90 = mpif90 for the PIXI/CONDA platforms) before
# falling back to whatever mpifort / mpif90 is first on PATH.

MAKE_INC="${GACODE_ROOT}/platform/build/make.inc.${GACODE_PLATFORM:-}"

# mk_value NAME: the value of make variable NAME in ${MAKE_INC} (its first
# "NAME =", "NAME :=" or "NAME ?=" line), with references to other variables
# (${X}, $(X), and the $\{X\} some platform files use) expanded from the same
# file, then from the environment.  Empty if the file or the variable is absent.
_MK_RE='\$[{(]([A-Za-z_][A-Za-z0-9_]*)[})]'
mk_value() {
    local name="$1" depth="${2:-0}" val
    [[ -n "${GACODE_PLATFORM:-}" && -f "${MAKE_INC}" ]] || return 0
    # (sed, not bash substitutions, to unescape $\{X\} and drop a trailing
    #  line-continuation backslash: bash 3.2, macOS's /bin/bash, differs there)
    val="$(sed -n "s/^[[:space:]]*${name}[[:space:]]*[:?]\{0,1\}=[[:space:]]*\(.*\)\$/\1/p" \
           "${MAKE_INC}" | head -1 \
           | sed -e 's/\\\([{}]\)/\1/g' -e 's/[[:space:]]*\\$//')"
    mk_expand "${val}" "${depth}"
}
mk_expand() {
    local val="$1" depth="$2" ref rep n=0
    while [[ "${val}" =~ ${_MK_RE} ]] && (( n < 20 )); do
        n=$((n + 1))
        ref="${BASH_REMATCH[1]}"
        rep=""
        if (( depth < 5 )); then
            rep="$(mk_value "${ref}" $((depth + 1)))"
        fi
        if [[ -z "${rep}" ]]; then
            rep="${!ref:-}"
        fi
        val="${val//"${BASH_REMATCH[0]}"/${rep}}"
    done
    # trim surrounding whitespace
    val="${val#"${val%%[![:space:]]*}"}"
    val="${val%"${val##*[![:space:]]}"}"
    printf '%s' "${val}"
}

GACODE_FC="$(mk_value FC)"
GACODE_FC="${GACODE_FC%%[[:space:]]*}"    # the compiler: first word of FC
if [[ -n "${NEO_FC:-}" ]]; then
    FC="${NEO_FC}"
elif [[ -n "${GACODE_FC}" ]] && command -v "${GACODE_FC}" &>/dev/null; then
    FC="${GACODE_FC}"
elif command -v mpifort &>/dev/null; then
    FC=mpifort
elif command -v mpif90 &>/dev/null; then
    FC=mpif90
else
    echo "ERROR: no MPI Fortran wrapper found (mpifort / mpif90)."
    echo "       In a pixi env, ensure openmpi-mpifort is installed."
    exit 1
fi

# --- Fortran flags -------------------------------------------------------------
# REAL must be 8 bytes (== c_double), as in the GACODE build.  The flag is
# compiler-specific, so take it from the platform's FMATH (-fdefault-real-8
# -fdefault-double-8 for gfortran, -real-size 64 for Intel, -s real64 for
# Cray, -r8 for NVHPC); NEO_FMATH overrides it, and without a make.inc the
# gfortran flags are used.  -I options in FMATH (FFTW / MKL include paths from
# site environment variables, which become a bare -I when the variable is not
# set) are dropped: neo_c_api.f90 needs only GACODE's module directory.  The gfortran-only flags are added only for gfortran
# (-fallow-argument-mismatch only from gfortran 10, which introduced it).
if [[ -n "${NEO_FMATH:-}" ]]; then
    FMATH_STR="${NEO_FMATH}"
else
    FMATH_STR="$(mk_value FMATH)"
    [[ -n "${FMATH_STR}" ]] || FMATH_STR="-fdefault-real-8 -fdefault-double-8"
fi
FMATH_FLAGS=()
for flag in ${FMATH_STR}; do
    case "${flag}" in
        -I*) ;;
        *)   FMATH_FLAGS+=("${flag}") ;;
    esac
done

GNU_FLAGS=()
if "${FC}" --version 2>/dev/null | head -1 | grep -q "GNU Fortran"; then
    GNU_FLAGS+=(-fall-intrinsics)
    GFC_MAJOR="$("${FC}" -dumpversion 2>/dev/null | cut -d. -f1)"
    if [[ "${GFC_MAJOR}" =~ ^[0-9]+$ ]] && (( GFC_MAJOR >= 10 )); then
        GNU_FLAGS+=(-fallow-argument-mismatch)
    fi
fi

# --- detect library prefix ---------------------------------------------------
if [[ -n "${CONDA_PREFIX:-}" ]]; then
    LIB_DIRS=(-L"${CONDA_PREFIX}/lib")
elif [[ -n "${PREFIX:-}" ]]; then
    LIB_DIRS=(-L"${PREFIX}/lib")
else
    LIB_DIRS=(-L/usr/local/lib -L/usr/lib)
fi

# All build artefacts (including the .so) live in neo_build/ — gitignored.
BUILD_DIR="${SCRIPT_DIR}/neo_build"
mkdir -p "${BUILD_DIR}"

echo "Building libneo_serial.so"
echo "  PLATFORM   : ${GACODE_PLATFORM:-<unset>}"
echo "  FC         : $FC"
echo "  FFLAGS     : -O2 -fPIC ${FMATH_FLAGS[*]} ${GNU_FLAGS[*]:-}"
echo "  NEO_SRC    : $NEO_SRC  (pre-built .o files)"
echo "  OUTPUT     : ${BUILD_DIR}/libneo_serial.so"

# ---------------------------------------------------------------------------
# Compile neo_c_api.f90  (only this file needs compiling)
# -I${GACODE_MOD} provides pre-built .mod files (neo_interface.mod etc.).
# Compiled from inside BUILD_DIR, so its own .mod lands there with every
# compiler (gfortran's -J is not portable).
# ---------------------------------------------------------------------------
echo "  Compiling neo_c_api.f90 ..."
( cd "${BUILD_DIR}" && "$FC" -O2 -fPIC \
    "${FMATH_FLAGS[@]}" \
    ${GNU_FLAGS[@]+"${GNU_FLAGS[@]}"} \
    -I"${GACODE_MOD}" \
    -c "${SCRIPT_DIR}/neo_c_api.f90" \
    -o "${BUILD_DIR}/neo_c_api.o" )

# ---------------------------------------------------------------------------
# Collect the pre-built NEO object files
# Excluded: neo.o (main program), neo_init.o (calls MPI_COMM_RANK/SIZE)
# ---------------------------------------------------------------------------
OBJECTS=()
for name in \
    neo_globals \
    neo_energy_grid \
    neo_interface \
    neo_allocate_profile \
    neo_umfpack \
    neo_sparse_solve \
    neo_equilibrium \
    neo_g_velocitygrids \
    neo_rotation \
    neo_nclass_dr \
    neo_theory \
    neo_transport \
    neo_3d_driver \
    neo_check \
    neo_compute_fcoll \
    neo_neural \
    neo_do \
    neo_error \
    neo_init_serial \
    neo_make_profiles \
    neo_read_input \
    neo_run \
    neo_spitzer \
    matconv; do

    obj="${NEO_SRC}/${name}.o"
    if [[ ! -f "$obj" ]]; then
        echo "ERROR: pre-built object not found: $obj"
        echo "       Rebuild GACODE: cd \${GACODE_ROOT} && make"
        exit 1
    fi
    OBJECTS+=("$obj")
done
OBJECTS+=("${BUILD_DIR}/neo_c_api.o")

# ---------------------------------------------------------------------------
# Pull in the gacode shared static archives that NEO depends on.
# These mirror EXTRA_LIBS from gacode/neo/Makefile.
# ---------------------------------------------------------------------------
EXTRA_LIBS=(
    "${GACODE_ROOT}/f2py/expro/expro_lib.a"
    "${GACODE_ROOT}/f2py/geo/geo_lib.a"
    "${GACODE_ROOT}/shared/math/math_lib.a"
    "${GACODE_ROOT}/shared/UMFPACK/UMFPACK_lib.a"
    "${GACODE_ROOT}/shared/nclass/nclass_lib.a"
)
for a in "${EXTRA_LIBS[@]}"; do
    if [[ ! -f "$a" ]]; then
        echo "ERROR: required gacode archive not found: $a"
        echo "       Build GACODE first: cd \${GACODE_ROOT} && make"
        exit 1
    fi
done

# ---------------------------------------------------------------------------
# Link shared library
# ---------------------------------------------------------------------------
echo "  Linking libneo_serial.so ..."
"$FC" -shared -fPIC \
    "${OBJECTS[@]}" \
    "${EXTRA_LIBS[@]}" \
    "${LIB_DIRS[@]}" \
    -llapack -lblas \
    -o "${BUILD_DIR}/libneo_serial.so"

echo ""
echo "SUCCESS: ${BUILD_DIR}/libneo_serial.so"
ls -lh "${BUILD_DIR}/libneo_serial.so"
