"""Checks the code on small problems, each solved by every method. Run it after any change:

  python code/check.py        the checks (under a minute)
  python code/check.py save   the same, then save the results, which later runs must match bit for bit

Every method completes every step; FFT-TFA at full degree and SCA's D equal the element-level LS operator, and a
uniform polarization causes no strain; every method matches the laminates' exact solutions (FFT-TFA at full degree too,
also on split clusters); SCA's fit matches SC-3; SCA with C0 = L_m equals FFT-TFA on one partition; stress-free
directions carry no stress; every method stops equally accurately; the reference equals Spectral LS bit for bit. Every
problem runs on Willot's kernel, the laminate and the fiber on Moulinec–Suquet's too. Saved results hold only at the
thread count they were saved with; config.py, the cache and code/output are not touched.
"""

import contextlib
import io
import itertools
import sys
import tempfile
import pathlib

import config  # first: it sets the thread count before numpy loads
from config import strain
import numpy as np

import cell
import fft_tfa_model
import ls_model
import newton
import run
import sca_model
import tfa_model
from material import get_eigenstrain_sensitivity, radial_return, get_unloaded_plastic_state

saved_results_path = pathlib.Path(__file__).parent / "check_saved_results.npz"

# The stiffly contrasted materials of every problem.
check_materials = dict(matrix=dict(E=100e6, poisson=0.19, yield_stress=1.0e6, hardening=10e6),
                       inclusion=dict(E=10e9, poisson=0.3, yield_stress=np.inf, hardening=0))

def get_check_entries(partitions, spectral_elements, matrix_clusters=1, degree=1, own_elements=None):
    """One entry of each method; with own_elements, FFT-TFA, SCA and TFA on that mesh instead of clustered_mesh."""
    own_mesh = {} if own_elements is None else {"elements": own_elements}
    return {"fft_tfa": [dict(partitions=partitions, matrix_clusters=matrix_clusters, inclusion_clusters=1,
                             degree=degree, **own_mesh)],
            "sca": [dict(matrix_clusters=matrix_clusters, inclusion_clusters=1, C0="self-consistent", **own_mesh)],
            "spectral_ls": [dict(elements=spectral_elements, C0="midpoint")],
            "tfa": [dict(partitions=partitions, matrix_clusters=matrix_clusters, inclusion_clusters=1, **own_mesh)]}

def get_cyclic_load(max_strain):
    """Out, to the opposite and back to zero: unloading and reverse yielding."""
    opposite = [-component for component in max_strain]
    return {"all_load_paths": {"check": [max_strain, opposite, strain()]}, "steps_to_first_turning_point": 4}

def get_monotonic_load(max_strain):
    """Straight out to the given strain."""
    return {"all_load_paths": {"check": [max_strain]}, "steps_to_first_turning_point": 12}

# The problems' geometries.
check_geometries = {
    "fiber": dict(shape="fiber", radius=0.35e-3),
    "sphere": dict(shape="sphere", radius=0.35e-3),
    "laminate": dict(shape="laminate", thickness=(3 / 9) * 1e-3),
    "cut laminate": dict(shape="laminate", thickness=(7 / 27) * 1e-3),
    "z laminate": dict(shape="laminate_z", thickness=(3 / 9) * 1e-3),
    "random fibers": dict(shape="random fibers", count=6, volume_fraction=0.3, gap=1 / 27, seed=1),
    "random spheres": dict(shape="random spheres", count=4, volume_fraction=0.2, gap=1 / 12, seed=1),
}

# Every config.py input the problems and solvers read, pinned: 27² elements, a hardening matrix.
pinned_inputs = {
    "cell_side": 1e-3, "all_geometries": check_geometries, "geometry": "fiber", "clustered_mesh": 27,
    "element_kernel": "Willot",
    "all_materials": {"check": check_materials}, "materials": "check", "load_path": "check",
    "unloaded_directions": "fixed",
    **get_check_entries(partitions=9, spectral_elements=27),
    **get_monotonic_load(strain(e11=0.015, e22=0.020, g12=0.03)),
    "convergence_tolerance": 1e-6, "residual_strain_scale_floor": 1e-4, "newton_max_iterations": 50,
    "krylov_tolerance": 1e-3, "gmres_restart": 50, "gmres_max_restarts": None, "cg_max_iterations": None,
    "divergence_limit": 1e3, "tfa_divergence_limit": 1.0, "tfa_columns_per_solve": 100,
    "sca_reference_tolerance": 1e-3, "sca_max_reference_updates": 10, "sca_pure_shear_tolerance": 1e-12,
    "sca_kernel_parts_tolerance": 1e-10, "sca_assembly_rows": 600,
    # Small, so FFT-TFA's pair counts come in several batches.
    "fft_tfa_pair_count_elements": 2000,
    "tfa_factorization_ordering": "MMD_AT_PLUS_A",
    "line_search_sufficient_decrease": 1e-4, "line_search_step_reduction": 0.5, "line_search_max_reductions": 10,
    "k_means_iterations": 50, "k_means_seed": 0, "k_means_start": "++",
    "placement_attempts": 100000,
    "push_margin": 1e-3, "push_passes": 10000, "reference": None, "k_means_features_C0": "midpoint",
    "memory_limit_GB": None, "map_turning_point": "last"}

# What each problem changes from pinned_inputs.
check_problems = {
    # A layer with every interface-normal component loaded; exact solution known. Spectral LS on 9² elements: the
    # only test of Spectral LS coarser than the mesh.
    "laminate": {"geometry": "laminate", **get_cyclic_load(strain(e11=0.015, e22=0.020, g12=0.03, g13=0.01)),
                 **get_check_entries(partitions=9, spectral_elements=9)},
    # A 9² mesh set by clustered_mesh and by the entries' own elements: the two must agree bit for bit.
    "coarse laminate": {"geometry": "laminate", "clustered_mesh": 9,
                        **get_cyclic_load(strain(e11=0.015, e22=0.020, g12=0.03, g13=0.01)),
                        **get_check_entries(partitions=3, spectral_elements=9)},
    "coarse laminate, own mesh": {"geometry": "laminate",
                                  **get_cyclic_load(strain(e11=0.015, e22=0.020, g12=0.03, g13=0.01)),
                                  **get_check_entries(partitions=3, spectral_elements=9, own_elements=9)},
    # Interfaces cutting partitions: FFT-TFA's degree-1 far field cannot follow the step, so it is not exact here.
    "cut laminate": {"geometry": "cut laminate", **get_cyclic_load(strain(g12=0.03))},
    # A fiber with mixed partitions; the reference at the working resolution must equal Spectral LS.
    "fiber": {"reference": dict(elements=27, C0="midpoint")},
    # The layer normal to z on 9³: the only test of ξ_z, and (on 18³) of Spectral LS finer than the mesh.
    "z laminate": {"geometry": "z laminate", "clustered_mesh": 9,
                   **get_cyclic_load(strain(e11=0.020, e33=0.015, g23=0.03, g13=0.01)),
                   **get_check_entries(partitions=3, spectral_elements=18)},
    # A sphere on 12³: mixed partitions in 3D.
    "sphere": {"geometry": "sphere", "clustered_mesh": 12,
               **get_monotonic_load(strain(e11=0.015, e33=0.020, g13=0.03)),
               **get_check_entries(partitions=4, spectral_elements=12)},
    # k-means in 3D, and FFT-TFA's degree 2 along a load path.
    "k-means sphere": {"geometry": "sphere", "clustered_mesh": 12,
                       **get_monotonic_load(strain(e11=0.015, e33=0.020, g13=0.03)),
                       **get_check_entries(partitions=4, spectral_elements=12, matrix_clusters=2, degree=2)},
    # Random fibers with k-means clusters.
    "random fibers": {"geometry": "random fibers",
                      **get_check_entries(partitions=9, spectral_elements=27, matrix_clusters=2)},
    # Random spheres on 12³ with k-means clusters.
    "random spheres": {"geometry": "random spheres", "clustered_mesh": 12,
                       **get_monotonic_load(strain(e11=0.015, e33=0.020, g13=0.03)),
                       **get_check_entries(partitions=4, spectral_elements=12, matrix_clusters=2)},
    # Stress-free directions. The inclusion then carries far less stress, so tighter tolerances. SCA gets four clusters
    # per phase on the sphere (one settles too slowly) and C0 = L_m on the fiber, where its stopping accuracy is checked.
    "laminate, stress-free": {"geometry": "laminate", "unloaded_directions": "free", "convergence_tolerance": 1e-8,
                              **get_cyclic_load(strain(e11=0.015, g12=0.03)),
                              **get_check_entries(partitions=9, spectral_elements=9)},
    "fiber, stress-free": {"unloaded_directions": "free", "convergence_tolerance": 1e-7,
                           **get_monotonic_load(strain(e11=0.02)),
                           "sca": [dict(matrix_clusters=1, inclusion_clusters=1, C0="matrix")]},
    "sphere, stress-free": {"geometry": "sphere", "clustered_mesh": 12, "unloaded_directions": "free",
                            "convergence_tolerance": 1e-7, **get_monotonic_load(strain(e33=0.02)),
                            **get_check_entries(partitions=4, spectral_elements=12),
                            "sca": [dict(matrix_clusters=4, inclusion_clusters=4, C0="self-consistent")]},
}

# Two problems again on Moulinec–Suquet's kernel.
for name in ("laminate", "fiber"):
    check_problems[f"{name}, Moulinec-Suquet"] = {**check_problems[name], "element_kernel": "Moulinec-Suquet"}

# Problems set two ways, which must agree bit for bit.
same_problems = [("coarse laminate", "coarse laminate, own mesh")]

# Methods not exact on a problem: reported, not judged.
inexact_methods = {"cut laminate": ("FFT-TFA",)}

# Where stopping accuracy is checked.
stopping_check_problems = ("fiber", "sphere", "fiber, stress-free", "sphere, stress-free")

## ------- Exact Laminate Solution ------- ##

# Each phase of a laminate has one uniform state, even in plasticity: in-plane strains equal the macro strain,
# tractions are continuous, and the phases average to the macro strain. The matrix's three interface-normal strains are
# the unknowns, found by Newton.

# The interface-normal components: ε11, γ12, γ13 along x; ε33, γ23, γ13 along z.
interface_normal_components_by_shape = {"laminate": [0, 3, 5], "laminate_z": [2, 4, 5]}

def get_phase_materials(materials):
    """One row per phase, matrix first."""
    rows = [np.flatnonzero(materials.phase == phase_id)[0] for phase_id in (0, 1)]
    return materials._make(field[rows] for field in materials)

def get_phase_strains(macro_strain, matrix_normal_strain, inclusion_fraction, interface_normal_components):
    """Each phase's strain, from the matrix's interface-normal strains."""
    phase_strains = np.tile(macro_strain, (2, 1))
    phase_strains[0, interface_normal_components] = matrix_normal_strain
    phase_strains[1, interface_normal_components] = ((macro_strain[interface_normal_components]
                                                      - (1 - inclusion_fraction) * matrix_normal_strain)
                                                     / inclusion_fraction)
    return phase_strains

def solve_laminate_step(macro_strain, matrix_normal_strain, phase_materials, phase_history, inclusion_fraction,
                        interface_normal_components):
    """Newton on the traction jump. Returns the matrix's normal strains, and the phases' plastic state and stress."""
    for _ in range(config.laminate_solver_max_iterations):
        phase_strains = get_phase_strains(macro_strain, matrix_normal_strain, inclusion_fraction,
                                          interface_normal_components)
        phase_state, phase_stress = radial_return(phase_strains, phase_materials, phase_history)
        traction_jump = (phase_stress[0] - phase_stress[1])[interface_normal_components]
        if np.abs(traction_jump).max() <= config.laminate_solver_tolerance * np.abs(phase_stress).max():
            return matrix_normal_strain, phase_state, phase_stress
        sensitivity = get_eigenstrain_sensitivity(phase_strains, phase_materials, phase_history)
        algorithmic_stiffness = phase_materials.L @ (np.eye(6) - sensitivity)
        normal_block = np.ix_(interface_normal_components, interface_normal_components)
        jacobian = (algorithmic_stiffness[0][normal_block]
                    + (1 - inclusion_fraction) / inclusion_fraction * algorithmic_stiffness[1][normal_block])
        matrix_normal_strain = matrix_normal_strain - np.linalg.solve(jacobian, traction_jump)
    raise RuntimeError(f"the laminate's exact solution did not converge at macro strain {macro_strain}.")

def get_laminate_phase_stress(clusters, applied_macro_strain):
    """Each phase's exact stress at every step, (steps, 2, 6)."""
    interface_normal_components = interface_normal_components_by_shape[cell.get_geometry()["shape"]]
    phase_materials = get_phase_materials(clusters.materials)
    inclusion_fraction = clusters.average(clusters.materials.phase)
    phase_history = get_unloaded_plastic_state(2)
    matrix_normal_strain = np.zeros(len(interface_normal_components))
    previous_macro_strain = np.zeros(6)
    phase_stress = np.zeros((len(applied_macro_strain), 2, 6))
    for step, macro_strain in enumerate(applied_macro_strain):
        matrix_normal_strain, phase_history, phase_stress[step] = solve_laminate_step(
            macro_strain, matrix_normal_strain + (macro_strain - previous_macro_strain)[interface_normal_components],
            phase_materials, phase_history, inclusion_fraction, interface_normal_components)
        previous_macro_strain = macro_strain
    return phase_stress

## ------- Differences ------- ##

def get_relative_difference(stress, other_stress):
    """The largest difference, relative to the other's largest value."""
    return np.abs(stress - other_stress).max() / np.abs(other_stress).max()

def get_stress_error(result, other_macro_stress, other_cluster_stress):
    """The largest macroscopic or cluster difference, each phase on its own stress scale."""
    phase = result.clusters.materials.phase
    return max(get_relative_difference(result.macro_stress, other_macro_stress),
               *(get_relative_difference(result.cluster_stress[:, in_phase], other_cluster_stress[:, in_phase])
                 for in_phase in (phase == 0, phase == 1)))

def get_laminate_error(result):
    """A result against the laminate's exact solution at the strain it reached."""
    exact_phase_stress = get_laminate_phase_stress(result.clusters, result.macro_strain)
    exact_cluster_stress = exact_phase_stress[:, result.clusters.materials.phase]
    return get_stress_error(result, result.clusters.average(np.moveaxis(exact_cluster_stress, 1, 0)),
                            exact_cluster_stress)

## ------- Interactions, and the Patch Test ------- ##

def get_interaction_error(clusters, get_strain_change):
    """An interaction (C0 = L_m) against Γ0 applied on the elements to random cluster polarizations and averaged per
    cluster: FFT-TFA at full degree and SCA's D must agree to round-off."""
    shape, matrix_L = clusters.mesh.element_shape, cell.get_matrix_L()
    polarization = 1e6 * np.random.default_rng(0).standard_normal((clusters.cluster_count, 6))
    kernel = ls_model.get_P0_transformed(shape, matrix_L)
    element_strain = ls_model.apply_on_lattice(
        kernel, np.linalg.solve(matrix_L, polarization[clusters.element_cluster].T).T)
    element_average = np.zeros((clusters.cluster_count, 6))
    np.add.at(element_average, clusters.element_cluster, element_strain)
    element_average /= clusters.element_counts[:, None]
    return get_relative_difference(get_strain_change(polarization), element_average)

def solve_load_path(solver):
    """A solver along the load path, quietly, fields at every step."""
    load_path = run.get_load_path()
    with contextlib.redirect_stdout(io.StringIO()):
        return run.run_load_path("check", solver, load_path.applied_macro_strain,
                                 np.arange(len(load_path.applied_macro_strain)))

def get_patch_test_error(clusters, degree):
    """The strain a uniform polarization causes (it must be none), relative to L_m⁻¹ τ."""
    interaction = fft_tfa_model.get_interaction(clusters, degree)
    unit_strain = np.array(strain(e11=1.0, e22=0.5, g12=0.3))
    polarization = np.tile(cell.get_matrix_L() @ unit_strain, (clusters.cluster_count, 1))
    return np.abs(fft_tfa_model.get_strain_change(interaction, polarization)).max() / np.abs(unit_strain).max()

# Partition shapes whose basis is checked: wide, since round-off hurts high degrees from about 8 across.
basis_check_shapes = [(1, 3, 3), (1, 8, 8), (1, 16, 16), (4, 4, 4), (8, 8, 8)]

def get_basis_error(block_shape, degree):
    """The basis's error from orthonormal with the constant first, or infinity if its count is wrong."""
    basis = fft_tfa_model.get_polynomial_basis(np.array(block_shape), degree)
    basis = basis.reshape(-1, basis.shape[-1])
    axis_degrees = [range(min(degree, size - 1) + 1) for size in block_shape if size > 1]
    expected_count = sum(1 for e in itertools.product(*axis_degrees) if sum(e) <= degree)
    if basis.shape[1] != expected_count:
        return np.inf
    constant = np.full(len(basis), 1 / np.sqrt(len(basis)))
    return max(np.abs(basis.T @ basis - np.eye(basis.shape[1])).max(), np.abs(basis[:, 0] - constant).max())

def check_polynomial_basis():
    """The basis on every shape, at degrees 0, 2 and full."""
    all_passed = True
    for block_shape in basis_check_shapes:
        full = int(np.sum(np.array(block_shape) - 1))
        for degree in (0, 2, full):
            error = get_basis_error(block_shape, degree)
            all_passed &= report_error(f"polynomial basis on {block_shape} elements at degree {degree}: "
                                       "orthonormal, constant first, complete", error,
                                       config.interaction_check_tolerance)
    return all_passed

def solve_at_full_degree(clusters):
    """FFT-TFA at full degree: the exact clustered equation."""
    return solve_load_path(fft_tfa_model.FFTTFASolver(clusters, "full"))

def get_split_clusters(mesh):
    """Phase parts, each matrix part cut in two along y."""
    side, block = mesh.element_shape[2], mesh.partition_size[2]
    element_rows = (np.arange(mesh.element_count) // side) % side
    in_second_half = element_rows % block >= block // 2
    keys = 3 * mesh.element_partition + np.where(mesh.element_phase == 1, 2, in_second_half)
    return cell.get_clusters(mesh, np.unique(keys, return_inverse=True)[1])

def solve_on_split_clusters(mesh):
    """FFT-TFA at full degree and TFA on split clusters."""
    clusters = get_split_clusters(mesh)
    return {"FFT-TFA at full degree": solve_at_full_degree(clusters),
            "TFA": solve_load_path(tfa_model.TFASolver(clusters))}

## ------- SCA: its Reference Stiffness, and FFT-TFA on One Partition ------- ##

def get_sca_clusters():
    """The SCA entry's clusters."""
    return run.get_entry_clusters(next(entry for entry in run.get_entries() if entry.method == "SCA"))

def to_tensor(voigt, shear_factor):
    """A symmetric 3 × 3 tensor from Voigt, shears times shear_factor (½ for strain, 1 for stress)."""
    (xx, yy, zz), (xy, yz, xz) = voigt[:3], shear_factor * voigt[3:]
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])

def get_reference_fit_error():
    """fit_reference against least squares on the 3 × 3 tensors, for random increments (μ alone where indefinite)."""
    rng = np.random.default_rng(0)
    previous_lambda = 0.5
    errors = []
    for _ in range(20):
        strain_increment, stress_increment = rng.standard_normal(6), rng.standard_normal(6)
        strain_tensor, stress_tensor = to_tensor(strain_increment, 0.5), to_tensor(stress_increment, 1.0)
        volumetric = (np.trace(strain_tensor) * np.eye(3)).ravel()
        columns = np.column_stack([volumetric, 2 * strain_tensor.ravel()])
        exact, *_ = np.linalg.lstsq(columns, stress_tensor.reshape(-1), rcond=None)
        lame_lambda, mu = exact
        if not (mu > 0 and 3 * lame_lambda + 2 * mu > 0):
            (mu,), *_ = np.linalg.lstsq(columns[:, 1:], stress_tensor.reshape(-1) - previous_lambda * volumetric,
                                        rcond=None)
            exact = np.array([previous_lambda, mu])
        fitted = np.array(sca_model.fit_reference(strain_increment, stress_increment, previous_lambda))
        errors.append(np.abs(fitted - exact).max() / np.abs(exact).max())
    return max(errors)

def get_self_consistent_error():
    """On a laminate, where SCA is exact, each step's (λ, μ) must be SC-3 of the exact increments."""
    clusters = get_sca_clusters()
    solver = sca_model.SCASolver(clusters, "self-consistent")
    plastic_history = get_unloaded_plastic_state(clusters.cluster_count)
    reached_macro_strain, fitted = [], []
    for macro_strain in run.get_load_path().applied_macro_strain:
        step_result = solver.solve_step(macro_strain, plastic_history)
        plastic_history = step_result.plastic_state
        reached_macro_strain.append(solver.get_mean_strain(step_result.strain, macro_strain))
        fitted.append((solver.lame_lambda, solver.mu))
    exact_phase_stress = get_laminate_phase_stress(clusters, reached_macro_strain)
    exact_macro_stress = clusters.average(np.moveaxis(exact_phase_stress[:, clusters.materials.phase], 1, 0))
    previous_macro_strain, previous_macro_stress, errors = np.zeros(6), np.zeros(6), []
    exact_lambda = sca_model.get_matrix_lame_constants()[0]
    for macro_strain, macro_stress, (lame_lambda, mu) in zip(reached_macro_strain, exact_macro_stress, fitted):
        exact_lambda, exact_mu = sca_model.fit_reference(macro_strain - previous_macro_strain,
                                                         macro_stress - previous_macro_stress, exact_lambda)
        errors.append(max(abs(lame_lambda - exact_lambda) / abs(exact_lambda), abs(mu - exact_mu) / exact_mu))
        previous_macro_strain, previous_macro_stress = macro_strain, macro_stress
    return max(errors)

def get_one_partition_error():
    """SCA with C0 = L_m against FFT-TFA on one partition: one equation, two codes."""
    clusters = get_sca_clusters()
    sca = solve_load_path(sca_model.SCASolver(clusters, "matrix"))
    fft_tfa = solve_load_path(fft_tfa_model.FFTTFASolver(clusters, 0))
    return get_stress_error(sca, fft_tfa.macro_stress, fft_tfa.cluster_stress)

## ------- Checks ------- ##

def solve_check_problem(problem_inputs, cache_folder):
    """Every method's results, config's inputs set in memory, quietly."""
    for name, value in {**pinned_inputs, **problem_inputs}.items():
        if not hasattr(config, name):
            raise AttributeError(f"config.py has no input {name}: update check.py's pinned_inputs or check_problems")
        setattr(config, name, value)
    config.cache_folder = cache_folder
    config.check_inputs()
    load_path = run.get_load_path()
    with contextlib.redirect_stdout(io.StringIO()):
        results, _ = run.solve_all(load_path, np.arange(len(load_path.applied_macro_strain)))
    return results

def report(passed, description):
    """Print PASS or FAIL."""
    print(f"[{'PASS' if passed else 'FAIL'}] {description}")
    return passed

def report_error(description, error, tolerance):
    """PASS when the error is within the tolerance."""
    return report(error <= tolerance, f"{description} (largest relative difference {error:.1e}, tolerance "
                                      f"{tolerance:.0e})")

def check_laminate(problem_name, results):
    """Every method, and FFT-TFA at full degree, against the exact solution."""
    clusters = run.get_partition_clusters(config.fft_tfa[0])
    tolerance = config.laminate_tolerance
    all_passed = True
    for method, result in results.items():
        error = get_laminate_error(result)
        if method in inexact_methods.get(problem_name, ()):
            print(f"[INFO] {problem_name}: {method} differs from the exact solution by {error:.1e} (not exact by "
                  "design)")
            continue
        all_passed &= report_error(f"{problem_name}: {method} matches the exact solution", error, tolerance)
    error = get_laminate_error(solve_at_full_degree(clusters))
    all_passed &= report_error(f"{problem_name}: FFT-TFA at full degree matches the exact solution", error, tolerance)
    error = get_self_consistent_error()
    all_passed &= report_error(f"{problem_name}: SCA's self-consistent (λ, μ) fit the exact solution's increments", error,
                               tolerance)
    if problem_name in ("laminate", "laminate, stress-free"):
        for method, result in solve_on_split_clusters(clusters.mesh).items():
            error = get_laminate_error(result)
            all_passed &= report_error(f"{problem_name}: {method} on clusters dividing a partition's matrix part "
                                       "matches the exact solution", error, tolerance)
    return all_passed

def check_stress_free(problem_name, results):
    """No macroscopic stress in the stress-free components."""
    stress_free = newton.get_stress_free_components()
    all_passed = True
    for method, result in results.items():
        free_stress = np.abs(result.macro_stress[:, stress_free]).max() / np.abs(result.macro_stress).max()
        all_passed &= report_error(f"{problem_name}: {method} carries no macroscopic stress in the stress-free "
                                   "directions", free_stress, config.stopping_accuracy_tolerance)
    return all_passed

def check_reference(problem_name, spectral_ls_result):
    """The reference at the working resolution equals Spectral LS bit for bit, and reloads unchanged."""
    load_path = run.get_load_path()
    with contextlib.redirect_stdout(io.StringIO()):
        (reference, _), (reloaded, _) = run.get_reference(load_path), run.get_reference(load_path)
    turning_steps = load_path.turning_steps
    fields = ("macro_stress", "cluster_stress", "accumulated_plastic_strain")
    return report(np.array_equal(reference.macro_stress, spectral_ls_result.macro_stress)
                  and np.array_equal(reference.cluster_stress, spectral_ls_result.cluster_stress[turning_steps])
                  and np.array_equal(reference.accumulated_plastic_strain,
                                     spectral_ls_result.accumulated_plastic_strain[turning_steps])
                  and all(np.array_equal(getattr(reference, field), getattr(reloaded, field)) for field in fields),
                  f"{problem_name}: the reference at the working resolution equals Spectral LS bit for bit, and loads "
                  "back from its cache unchanged")

def check_stopping_accuracy(problem_name, problem_inputs, results, cache_folder):
    """Every method against itself at tight_convergence_tolerance."""
    tolerance = config.tight_convergence_tolerance
    tight_results = solve_check_problem({**problem_inputs, "convergence_tolerance": tolerance}, cache_folder)
    all_passed = True
    for method, result in results.items():
        tight = tight_results[method]
        error = get_stress_error(result, tight.macro_stress, tight.cluster_stress)
        all_passed &= report_error(f"{problem_name}: {method} at convergence_tolerance against its solution at "
                                   f"{tolerance:.0e}", error, config.stopping_accuracy_tolerance)
    return all_passed

def get_result_arrays(problem_name, results):
    """The arrays to save, keyed "<problem>/<method>/<array>"."""
    return {f"{problem_name}/{method}/{field}": np.asarray(getattr(result, field))
            for method, result in results.items()
            for field in ("macro_stress", "cluster_stress", "newton_iterations_per_step",
                          "krylov_iterations_per_step", "completed_step_count")}

def check_problem(problem_name, problem_inputs, saved_results, cache_folder):
    """Every check of one problem: whether they all passed, and the problem's arrays to save."""
    results = solve_check_problem(problem_inputs, cache_folder)
    step_count = len(run.get_load_path().applied_macro_strain)
    all_passed = True
    for method, result in results.items():
        all_passed &= report(result.completed_step_count == step_count,
                             f"{problem_name}: {method} completed {result.completed_step_count} of {step_count} "
                             "load steps")
    if config.unloaded_directions == "free":
        all_passed &= check_stress_free(problem_name, results)
    if cell.get_geometry()["shape"] in interface_normal_components_by_shape:
        all_passed &= check_laminate(problem_name, results)
    if config.reference is not None:
        all_passed &= check_reference(problem_name, results["Spectral LS"])
    clusters = run.get_partition_clusters(config.fft_tfa[0])
    interaction = fft_tfa_model.get_interaction(clusters, "full")
    interaction_error = get_interaction_error(
        clusters, lambda polarization: fft_tfa_model.get_strain_change(interaction, polarization))
    all_passed &= report_error(f"{problem_name}: FFT-TFA's interaction at full degree matches the element-level LS "
                               "operator", interaction_error, config.interaction_check_tolerance)
    sca_clusters = get_sca_clusters()
    D = sca_model.SCASolver(sca_clusters, "matrix").D
    interaction_error = get_interaction_error(
        sca_clusters, lambda polarization: sca_model.get_strain_change(D, polarization))
    all_passed &= report_error(f"{problem_name}: SCA's interaction with C0 = L_m matches the element-level LS operator",
                               interaction_error, config.interaction_check_tolerance)
    all_passed &= report_error(f"{problem_name}: SCA with C0 = L_m matches FFT-TFA on one partition along the load "
                               "path", get_one_partition_error(), config.stopping_accuracy_tolerance)
    degree = config.fft_tfa[0]["degree"]
    patch_error = get_patch_test_error(clusters, degree)
    all_passed &= report_error(f"{problem_name}: FFT-TFA at degree {degree} gives a uniform polarization no strain",
                               patch_error, config.interaction_check_tolerance)
    arrays = get_result_arrays(problem_name, results)
    if problem_name in stopping_check_problems:
        all_passed &= check_stopping_accuracy(problem_name, problem_inputs, results, cache_folder)
    if saved_results is not None:
        changed = [name for name in arrays if name not in saved_results
                   or not np.array_equal(arrays[name], saved_results[name])]
        all_passed &= report(not changed, f"{problem_name}: identical to the saved results"
                             + "".join(f"\n       differs: {name}" for name in changed))
    return all_passed, arrays

def check_same_problem(problem_name, other_name, result_arrays):
    """Every result of two problems set in two ways (same_problems) must be identical, method by method."""
    prefix, other_prefix = f"{problem_name}/", f"{other_name}/"
    names = [name[len(prefix):] for name in result_arrays if name.startswith(prefix)]
    other_names = [name[len(other_prefix):] for name in result_arrays if name.startswith(other_prefix)]
    changed = [name for name in names
               if not np.array_equal(result_arrays[prefix + name], result_arrays.get(other_prefix + name))]
    return report(sorted(names) == sorted(other_names) and not changed,
                  f"{other_name}: identical to {problem_name}"
                  + "".join(f"\n       differs: {name}" for name in changed))

def main():
    """Runs every check (python code/check.py), and with save, saves the results if all pass."""
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode not in ("check", "save"):
        sys.exit(f"unknown option {mode!r}: use no option, or save")
    saved_results = None
    if mode == "check" and saved_results_path.exists():
        with np.load(saved_results_path) as saved:
            saved_results = {name: saved[name] for name in saved.files}

    all_passed = check_polynomial_basis()
    all_passed &= report_error("SC-3: SCA's fit of (λ, μ) matches least squares on the tensors", get_reference_fit_error(),
                               config.interaction_check_tolerance)
    result_arrays = {}
    with tempfile.TemporaryDirectory() as cache_folder:
        for problem_name, problem_inputs in check_problems.items():
            passed, arrays = check_problem(problem_name, problem_inputs, saved_results, pathlib.Path(cache_folder))
            all_passed &= passed
            result_arrays.update(arrays)
    for problem_name, other_name in same_problems:
        all_passed &= check_same_problem(problem_name, other_name, result_arrays)

    if saved_results is None and mode == "check":
        print("No results saved yet: run python code/check.py save to save them.")
    if mode == "save":
        if all_passed:
            np.savez(saved_results_path, **result_arrays)
            print(f"Results saved to {saved_results_path}")
        else:
            print("Results not saved, since not every check passed.")
    print("All checks passed." if all_passed else "Some checks FAILED.")
    sys.exit(0 if all_passed else 1)

if __name__ == "__main__":
    main()
