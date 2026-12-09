# Every setting lives here. Choose the problem (1) and the methods (2), then from the repository's folder:
#
#   python code/run.py preview    what the run would need, and the cross-section; solves nothing
#   python code/run.py            run it; results and figures go to a new folder in code/output/
#   python code/run.py replot     redraw the latest run;   python code/check.py   test the code

import math
import os
import pathlib

GPa, MPa = 1e9, 1e6
never = math.inf                 # yield stress of an elastic phase

def strain(e11=0, e22=0, e33=0, g12=0, g23=0, g13=0):
    """A macroscopic strain, shears as engineering shear (twice the tensor shear)."""
    return [e11, e22, e33, g12, g23, g13]

## ======= 1. The Problem ======= ##

# One name from each list in section 4.
geometry                    = "100 fibers, 35 %"
materials                   = "glass/PA, hot, elastic"
load_path                   = "transverse to 1 %, then shear"
# Directions the load path never strains: "fixed" (zero strain) or "free" (zero stress: uniaxial stress; appendix F).
unloaded_directions         = "free"

steps_to_first_turning_point = 15      # later lines keep the same step length

## ======= 2. What to Compare ======= ##

# A list of entries per method (empty: off), coarse to fine: one line on the error-against-time plot, the other
# figures drawing its last. A list of lists makes several lines (schemes), for example one per degree:
#   fft_tfa = [[dict(partitions=p, matrix_clusters=4, inclusion_clusters=1, degree=d) for p in (4, 8, 16)] for d in (2, 3)]

# The fine mesh FFT-TFA, SCA and TFA group into clusters, unless an entry sets its own elements.
clustered_mesh              = 1024        # elements per side

# The element kernel of every LS method (TFA is FE): "Willot" (2015, rotated staggered grid: smaller errors, less
# ringing) or "Moulinec-Suquet" (the original).
element_kernel              = "Willot"

# FFT-TFA (the lecture):
#   partitions          per side, dividing the mesh; best at most half an inclusion across
#   matrix_clusters     per partition's matrix part, by k-means (1 and 1: the phase parts, no k-means)
#   inclusion_clusters  per partition's inclusion part
#   degree              of each partition's polynomial summary: 1 or 2 usually; "full" is exact; memory grows fast
#   elements            optional: its own mesh instead of clustered_mesh
fft_tfa = [dict(elements=clustered_mesh, partitions=p, matrix_clusters=1, inclusion_clusters=1, degree=1) for p in (16, 32, 64,  128, 256)]

# SCA (Liu, Bessa & Liu 2016; appendix E), k-means over the whole cell, (6 × clusters)² doubles:
#   matrix_clusters, inclusion_clusters
#   C0                  "matrix" (FFT-TFA on one partition) or "self-consistent" (refitted every step)
#   elements            optional, as for FFT-TFA
# For example: sca = [dict(matrix_clusters=c, inclusion_clusters=c, C0="matrix") for c in (8, 32, 128)]
sca         = []

# Spectral LS (Moulinec–Suquet), one cluster per element:
#   elements            per side, its own mesh
#   C0                  "midpoint" or "matrix": changes its speed, not its answer
spectral_ls = [dict(elements=e, C0="midpoint") for e in (64, 128, 256)]

# TFA (appendix C), FE influence functions, cached, (6 × clusters)² doubles; settings as FFT-TFA's (no degree).
# For example: tfa = [dict(partitions=8, matrix_clusters=2, inclusion_clusters=1)]
tfa         = []

# What every method is compared with: Spectral LS on a multiple of clustered_mesh, cached (a first solve can take
# 30 min). Equal to clustered_mesh, errors are the models' alone; finer, they also hold the mesh's. None: no reference.
reference   = dict(elements=1024, C0="midpoint")

## ======= 3. Results, Figures and Computer ======= ##

results_name = "fibers35-elastic"   # names the results folder

# The turning point the maps show (1 is the first, or "last"). replot uses this section on a saved run.
map_turning_point           = "last"
field_maps_matrix_only      = True     # grey out the inclusion
# Colour scales (min, max); None: from the reference.
von_mises_range_MPa         = (None, None)
plastic_strain_range_percent = (None, None)

thread_count                = 1        # for every method alike
memory_limit_GB             = 5        # per entry; None: no limit

## ======= 4. Lists to Choose From ======= ##

all_geometries = {
    # Random fibers through the thickness, gap (a fraction of the side) apart; up to about 80 %.
    "10 fibers":     dict(shape="random fibers", count=10, volume_fraction=0.30, gap=2 / 128, seed=0),
    "20 fibers":     dict(shape="random fibers", count=20, volume_fraction=0.30, gap=2 / 128, seed=0),
    "100 fibers, 50 %": dict(shape="random fibers", count=100, volume_fraction=0.50, gap=2 / 256, seed=0),
    "100 fibers, 35 %": dict(shape="random fibers", count=100, volume_fraction=0.35, gap=2 / 256, seed=0),
    # Random spheres, placed alike.
    "16 spheres":    dict(shape="random spheres", count=16, volume_fraction=0.25, gap=2 / 64, seed=0),
    "one fiber":     dict(shape="fiber", radius=0.35e-3),          # centred, through the thickness
    "sphere":        dict(shape="sphere", radius=0.35e-3),         # centred
    "layer":         dict(shape="laminate", thickness=0.5e-3),     # centred, interfaces normal to x; exact solution
    "layer along z": dict(shape="laminate_z", thickness=0.5e-3),   # centred, interfaces normal to z; exact solution
}

# Isotropic elasticity, J2 plasticity with linear hardening (zero or above).
all_materials = {
    "glass/PA": dict(matrix=dict(E=2.1 * GPa, poisson=0.3, yield_stress=29 * MPa, hardening=139 * MPa),
                     inclusion=dict(E=72 * GPa, poisson=0.22, yield_stress=never, hardening=0)),
    # Provisional: the matrix scaled to hot PA (E 0.8 GPa), contrast 90 instead of 34, curve shape unchanged.
    "glass/PA, hot": dict(matrix=dict(E=0.8 * GPa, poisson=0.3, yield_stress=29 * MPa * 0.8 / 2.1,
                                      hardening=139 * MPa * 0.8 / 2.1),
                          inclusion=dict(E=72 * GPa, poisson=0.22, yield_stress=never, hardening=0)),
    # The same, elastic.
    "glass/PA, hot, elastic": dict(matrix=dict(E=0.8 * GPa, poisson=0.3, yield_stress=never, hardening=0),
                                  inclusion=dict(E=72 * GPa, poisson=0.22, yield_stress=never, hardening=0)),
    # Synthetic, for numerical tests.
    "contrast 100": dict(matrix=dict(E=100 * MPa, poisson=0.19, yield_stress=1 * MPa, hardening=10 * MPa),
                         inclusion=dict(E=10 * GPa, poisson=0.3, yield_stress=never, hardening=0)),
}

# Straight lines through each turning point in turn.
all_load_paths = {
    "biaxial":                [strain(e11=0.025, e22=0.025)],
    "biaxial cyclic":         [strain(e11=0.02, e22=0.02), strain(e11=-0.02, e22=-0.02), strain()],
    "transverse":             [strain(e11=0.025)],
    "along the fibers":       [strain(e33=0.05)],
    "transverse to 2.5 %, then shear": [strain(e11=0.025), strain(e11=0.025, g12=0.015)],
    "transverse to 1 %, then shear":   [strain(e11=0.01), strain(e11=0.01, g12=0.01)],
}

## ======= 5. Solver Details (rarely changed) ======= ##

cell_side                   = 1e-3     # m

# Newton–Krylov, shared by every method: converged when the strain residual over the imposed strain (at least
# residual_strain_scale_floor) is below convergence_tolerance, in matrix units for every method (LS-10, appendix B.3).
convergence_tolerance       = 1e-6
residual_strain_scale_floor = 1e-4
newton_max_iterations       = 50
# GMRES and CG stop below krylov_tolerance times the Newton residual; None: scipy's defaults.
krylov_tolerance            = 1e-2
gmres_restart               = 50
gmres_max_restarts          = None
cg_max_iterations           = None
# Backtracking line search.
line_search_sufficient_decrease = 1e-4
line_search_step_reduction  = 0.5
line_search_max_reductions  = 10
# A step diverges past this times its first residual (TFA starts from its exact elastic predictor).
divergence_limit            = 1e3
tfa_divergence_limit        = 1.0

# SCA's self-consistent C0: refit until (λ, μ) change by less than this (Liu–Bessa–Liu: 0.1 %).
sca_reference_tolerance     = 1e-3
sca_max_reference_updates   = 10
# Pure shear keeps λ; D's kernel parts must rebuild Γ0 to this; D assembled this many rows at a time.
sca_pure_shear_tolerance    = 1e-12
sca_kernel_parts_tolerance  = 1e-10
sca_assembly_rows           = 600

# FFT-TFA's pair counts (FT-2), this many window elements at a time (2²⁰: about 50 MB).
fft_tfa_pair_count_elements = 2**20

# k-means (scipy), on features from six elastic Spectral LS solves with this C0.
k_means_iterations          = 50
k_means_seed                = 0
k_means_start               = "++"
k_means_features_C0         = "midpoint"

# TFA's E and P, this many columns at a time; the factorization limits 3D to about 24³ (7 GB).
tfa_columns_per_solve       = 100
tfa_factorization_ordering  = "MMD_AT_PLUS_A"

# Random placement, then pushing overlapping pairs apart.
placement_attempts          = 100000
push_margin                 = 1e-3
push_passes                 = 10000

## ======= 6. Checks (check.py) ======= ##

# Laminates: every method within laminate_tolerance of the exact solution (25 × the largest measured).
laminate_tolerance          = 1e-5
laminate_solver_tolerance   = 1e-11
laminate_solver_max_iterations = 50
# Interactions against the element-level operator, and the patch test (measured below 1e-14).
interaction_check_tolerance = 1e-12
# Every method within stopping_accuracy_tolerance of its own tight solution, so none gains by stopping early.
tight_convergence_tolerance = 1e-11
stopping_accuracy_tolerance = 1e-5

## ======= Behind the Scenes ======= ##

# Nothing to change below: folders, threads, and the input checks, which run on import.

cache_folder = pathlib.Path(__file__).parent / "cache"
output_folder = pathlib.Path(__file__).parent / "output"

# numpy must load after this, so entry points import config first.
for thread_variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[thread_variable] = str(thread_count)

def get_schemes(listed):
    """A method's schemes: a list of entries is one, a list of lists one per inner list."""
    if all(isinstance(entry, dict) for entry in listed):
        return [list(listed)] if listed else []
    if all(isinstance(scheme, list) and scheme and all(isinstance(entry, dict) for entry in scheme) for scheme in listed):
        return [list(scheme) for scheme in listed]
    raise ValueError("A method's entries must be a list of dicts (one scheme) or a list of non-empty lists of dicts "
                     f"(one per scheme). Got {listed}.")

def get_all_entries(listed):
    """Every entry of a method's schemes."""
    return [entry for scheme in get_schemes(listed) for entry in scheme]

def get_clustered_elements(entry):
    """An entry's own elements, or clustered_mesh."""
    return entry.get("elements", clustered_mesh)

def check_entries(name, listed, needed_settings, optional_settings=()):
    """Every entry holds its method's settings (and optional ones only), none listed twice in a scheme."""
    for scheme in get_schemes(listed):
        if any(scheme.count(entry) > 1 for entry in scheme):
            raise ValueError(f"A scheme of {name} lists an entry twice: {scheme}.")
    for entry in get_all_entries(listed):
        if not set(needed_settings) <= set(entry) <= set(needed_settings) | set(optional_settings):
            raise ValueError(f"Each entry of {name} needs exactly {', '.join(needed_settings)}"
                             + (f", and may hold {', '.join(optional_settings)}" if optional_settings else "")
                             + f". Got {entry}.")

def check_geometry():
    """The geometry exists and fits in the cell."""
    if geometry not in all_geometries:
        raise ValueError(f"geometry must be one of all_geometries: {', '.join(all_geometries)}. Got {geometry!r}.")
    settings = all_geometries[geometry]
    shape = settings["shape"]
    if shape in ("fiber", "sphere"):
        if not 0 < settings["radius"] < cell_side / 2:
            raise ValueError(f"{geometry!r}: radius must be positive and below half the cell's side, so neighbouring "
                             f"inclusions do not touch. Got {settings['radius']}.")
    elif shape in ("laminate", "laminate_z"):
        if not 0 < settings["thickness"] < cell_side:
            raise ValueError(f"{geometry!r}: thickness must lie between zero and the cell's side. "
                             f"Got {settings['thickness']}.")
    elif shape in ("random fibers", "random spheres"):
        if not 0 < settings["volume_fraction"] < 1:
            raise ValueError(f"{geometry!r}: volume_fraction must lie between 0 and 1. "
                             f"Got {settings['volume_fraction']}.")
        # An inclusion and its own periodic image must keep the gap too.
        share = settings["volume_fraction"] / settings["count"]
        diameter = 2 * cell_side * (math.sqrt(share / math.pi) if shape == "random fibers"
                                    else (3 * share / (4 * math.pi)) ** (1 / 3))
        if diameter + settings["gap"] * cell_side >= cell_side:
            raise ValueError(f"{geometry!r}: an inclusion's diameter plus gap must be below the cell's side, so it "
                             "does not touch its own periodic image.")
    else:
        raise ValueError(f"{geometry!r}: shape must be \"random fibers\", \"random spheres\", \"fiber\", \"sphere\", "
                         f"\"laminate\" or \"laminate_z\". Got {shape!r}.")

def check_inputs():
    """Stop on an input the code cannot run with, naming the setting."""
    check_geometry()
    if materials not in all_materials:
        raise ValueError(f"materials must be one of all_materials: {', '.join(all_materials)}. Got {materials!r}.")
    if min(phase["hardening"] for phase in all_materials[materials].values()) < 0:
        raise ValueError("The hardening moduli must be zero or above: softening is not supported.")
    if load_path not in all_load_paths:
        raise ValueError(f"load_path must be one of all_load_paths: {', '.join(all_load_paths)}. Got {load_path!r}.")
    if not any(all_load_paths[load_path][0]):
        raise ValueError("A load path's first turning point must not be zero: it sets the step length.")
    if unloaded_directions not in ("fixed", "free"):
        raise ValueError(f"unloaded_directions must be \"fixed\" or \"free\". Got {unloaded_directions!r}.")
    if steps_to_first_turning_point < 1:
        raise ValueError("steps_to_first_turning_point must be at least 1.")

    if not (fft_tfa or sca or spectral_ls or tfa):
        raise ValueError("Nothing to run: fft_tfa, sca, spectral_ls and tfa are all empty.")
    if element_kernel not in ("Willot", "Moulinec-Suquet"):
        raise ValueError(f"element_kernel must be \"Willot\" or \"Moulinec-Suquet\". Got {element_kernel!r}.")
    check_entries("fft_tfa", fft_tfa, ("partitions", "matrix_clusters", "inclusion_clusters", "degree"), ("elements",))
    check_entries("sca", sca, ("matrix_clusters", "inclusion_clusters", "C0"), ("elements",))
    check_entries("spectral_ls", spectral_ls, ("elements", "C0"))
    check_entries("tfa", tfa, ("partitions", "matrix_clusters", "inclusion_clusters"), ("elements",))
    for entry in get_all_entries(fft_tfa) + get_all_entries(tfa):
        if get_clustered_elements(entry) % entry["partitions"] != 0:
            raise ValueError(f"partitions={entry['partitions']} must divide the mesh's "
                             f"{get_clustered_elements(entry)} elements per side. Got {entry}.")
    for entry in get_all_entries(fft_tfa) + get_all_entries(sca) + get_all_entries(tfa):
        if min(entry["matrix_clusters"], entry["inclusion_clusters"]) < 1:
            raise ValueError(f"The cluster counts must be at least 1. Got {entry}.")
    for entry in get_all_entries(sca):
        if entry["C0"] not in ("matrix", "self-consistent"):
            raise ValueError(f"SCA's C0 must be \"matrix\" or \"self-consistent\". Got {entry}.")
    for entry in get_all_entries(fft_tfa):
        if entry["degree"] != "full" and not (isinstance(entry["degree"], int) and entry["degree"] >= 0):
            raise ValueError(f"degree must be \"full\" or an integer from 0. Got {entry}.")
    if reference is not None:
        check_entries("reference", [reference], ("elements", "C0"))
        if reference["elements"] % clustered_mesh != 0:
            raise ValueError("reference's elements must be a multiple of clustered_mesh.")
    for C0 in [entry["C0"] for entry in get_all_entries(spectral_ls)] + [k_means_features_C0] + ([reference["C0"]] if reference else []):
        if C0 not in ("midpoint", "matrix"):
            raise ValueError(f"A reference stiffness C0 must be \"midpoint\" or \"matrix\". Got {C0!r}.")

    if map_turning_point != "last" and not 1 <= map_turning_point <= len(all_load_paths[load_path]):
        raise ValueError(f"map_turning_point must be \"last\" or from 1 to {len(all_load_paths[load_path])}, this load "
                         f"path's turning points. Got {map_turning_point!r}.")
    for name in ("von_mises_range_MPa", "plastic_strain_range_percent"):
        minimum, maximum = globals()[name]
        if minimum is not None and maximum is not None and minimum >= maximum:
            raise ValueError(f"{name}: the minimum must be below the maximum.")

check_inputs()
