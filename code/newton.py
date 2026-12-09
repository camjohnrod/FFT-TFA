"""What every method shares: one load step solved by Newton–Krylov with a line search.

A method writes the step as r(ε) = 0 in its strains (a row of 6 per cluster) and supplies evaluate (the residual) and
get_newton_correction (J δε = −r, by GMRES, or CG for Spectral LS). Also: 6 × 6 block helpers and the stress-free
directions (lecture, appendix F).
"""

from typing import NamedTuple
import numpy as np
import scipy.sparse
import scipy.sparse.linalg

import config
from material import PlasticState

class StepResult(NamedTuple):
    """A solved load step."""
    strain: np.ndarray
    stress: np.ndarray
    plastic_state: PlasticState
    newton_iteration_count: int
    krylov_iteration_count: int    # summed over the step's Newton corrections

class Evaluation(NamedTuple):
    """A method's state at one strain (which it may adjust, as TFA's elastic reset does)."""
    strain: np.ndarray
    plastic_state: PlasticState
    stress: np.ndarray
    residual: np.ndarray

class SolverDidNotConverge(RuntimeError):
    """A load step the method cannot solve: it stops there, the others carry on."""

## ------- Fields of 6 × 6 Blocks ------- ##

def apply_blocks(blocks, rows):
    """blocks[p] @ rows[p] for every p."""
    return np.einsum('pij,pj->pi', blocks, rows)

def assemble_blocks(blocks, rows, columns, shape):
    """A sparse matrix of 6 × 6 blocks at the given rows and columns, overlaps summed."""
    rows = np.broadcast_to(rows[:, :, None], blocks.shape)
    columns = np.broadcast_to(columns[:, None, :], blocks.shape)
    return scipy.sparse.coo_matrix((blocks.ravel(), (rows.ravel(), columns.ravel())), shape=shape).tocsr()

def get_block_indices(block_numbers):
    """The six rows of each numbered block."""
    return 6 * block_numbers[:, None] + np.arange(6)

def apply_sparse(matrix, rows):
    """A sparse matrix on stacked rows of 6."""
    return (matrix @ rows.reshape(-1)).reshape(-1, 6)

## ------- Residual Size ------- ##

# Tensor norms from Voigt components: a strain's engineering shear counts ½, a stress's shear 2 (lecture, appendix I).
tensor_norm_weights = np.array([1, 1, 1, 0.5, 0.5, 0.5])
stress_norm_weights = 1 / tensor_norm_weights

def get_strain_norm(strain, average=np.mean):
    """The root mean square of each row's tensor norm."""
    squared_tensor_norms = np.sum(tensor_norm_weights * np.atleast_2d(strain)**2, axis=1)
    return np.sqrt(average(squared_tensor_norms))

def get_relative_residual(residual, macro_strain, average):
    """The residual over the imposed strain, never over less than residual_strain_scale_floor."""
    strain_scale = max(get_strain_norm(macro_strain), config.residual_strain_scale_floor)
    return get_strain_norm(residual, average) / strain_scale

## ------- Stress-Free Directions (SF-1, SF-3) ------- ##

def get_stress_free_components():
    """SF-1: with unloaded_directions "free", the components the load path never strains carry no stress."""
    if config.unloaded_directions == "fixed":
        return np.zeros(6, dtype=bool)
    return ~np.any(np.array(config.all_load_paths[config.load_path], dtype=float) != 0, axis=0)

def get_free_compliance(stiffness, stress_free):
    """SF-3: the inverse of the stiffness's stress-free block, zero elsewhere."""
    free_compliance = np.zeros((6, 6))
    free_block = np.ix_(stress_free, stress_free)
    free_compliance[free_block] = np.linalg.inv(stiffness[free_block])
    return free_compliance

def get_free_strain(free_compliance, C0, mean_polarization, macro_strain):
    """SF-2: the mean strain an LS cell takes in its stress-free components, −S_F (C0 ε̄ + ⟨τ⟩)."""
    return -free_compliance @ (C0 @ macro_strain + mean_polarization)

## ------- Newton Correction by GMRES ------- ##

def solve_by_gmres(apply_jacobian, residual, apply_preconditioner=None):
    """J δε = −r by GMRES to krylov_tolerance, the preconditioner on the right (so it changes only the iterations).
    Returns δε and the iteration count."""
    def apply_flat_jacobian(flat_vector):
        vector = flat_vector.reshape(-1, 6)
        return apply_jacobian(vector if apply_preconditioner is None else apply_preconditioner(vector)).reshape(-1)

    system_size = residual.size
    jacobian = scipy.sparse.linalg.LinearOperator((system_size, system_size), matvec=apply_flat_jacobian)
    iteration_count = 0

    def count_iteration(_):
        nonlocal iteration_count
        iteration_count += 1

    solution, info = scipy.sparse.linalg.gmres(jacobian, -residual.reshape(-1), rtol=config.krylov_tolerance,
                                               restart=config.gmres_restart, maxiter=config.gmres_max_restarts,
                                               callback=count_iteration, callback_type='pr_norm')
    if info != 0:
        raise SolverDidNotConverge(f"GMRES did not converge inside a Newton iteration (info {info}). Loosen "
                                   "krylov_tolerance or raise gmres_restart")
    solution = solution.reshape(-1, 6)
    return (solution if apply_preconditioner is None else apply_preconditioner(solution)), iteration_count

## ------- The Newton Loop ------- ##

class Solver:
    """One method along the load path. A subclass supplies evaluate and get_newton_correction, and may change
    start_step, measure_residual and divergence_limit. offline_from_cache: (seconds, peak MB) of offline work loaded
    from the cache, which run.py counts as done now."""
    offline_from_cache = (0.0, 0.0)

    def __init__(self, clusters, unknown_count, stress_free=None):
        self.clusters = clusters
        self.stress_free = get_stress_free_components() if stress_free is None else stress_free
        self.previous_strain = np.zeros((unknown_count, 6))
        self.previous_macro_strain = np.zeros(6)

    def start_over(self):
        """Forget the steps solved so far."""
        self.previous_strain = np.zeros_like(self.previous_strain)
        self.previous_macro_strain = np.zeros(6)

    def start_step(self, macro_strain, plastic_history):
        """The previous step's strain plus the macro strain increment."""
        return self.previous_strain + (macro_strain - self.previous_macro_strain)

    def get_mean_strain(self, strain, macro_strain):
        """The imposed strain, and in the stress-free components the clusters' average."""
        return np.where(self.stress_free, self.clusters.average(strain), macro_strain)

    def measure_residual(self, residual):
        """The residual as convergence judges it."""
        return residual

    def divergence_limit(self):
        """How far the relative residual may grow before the step diverges."""
        return config.divergence_limit

    def get_relative_residual(self, evaluation, macro_strain):
        """The measured residual relative to the imposed strain."""
        return get_relative_residual(self.measure_residual(evaluation.residual), macro_strain,
                                     self.clusters.average)

    def take_step(self, current, correction, relative_residual, macro_strain, plastic_history):
        """Backtracking line search: the full Newton step if it lowers the residual enough, else shorter steps."""
        step_length = 1.0
        for _ in range(config.line_search_max_reductions + 1):
            trial = self.evaluate(current.strain + step_length * correction, macro_strain, plastic_history)
            trial_relative_residual = self.get_relative_residual(trial, macro_strain)
            if trial_relative_residual < (1 - config.line_search_sufficient_decrease * step_length) * relative_residual:
                break
            step_length *= config.line_search_step_reduction
        return trial, trial_relative_residual

    def solve_step(self, macro_strain, plastic_history):
        """Newton until the relative residual is below convergence_tolerance. Diverging is measured against the larger
        of 1 and the first residual, which may exceed the imposed strain near a zero crossing."""
        current = self.evaluate(self.start_step(macro_strain, plastic_history), macro_strain, plastic_history)
        relative_residual = first_relative_residual = self.get_relative_residual(current, macro_strain)
        newton_iteration_count = krylov_iteration_count = 0
        while True:
            if (not np.isfinite(relative_residual)
                    or relative_residual > self.divergence_limit() * max(1.0, first_relative_residual)):
                raise SolverDidNotConverge(f"diverged after {newton_iteration_count} Newton iterations (relative "
                                           f"residual {relative_residual:.3e})")
            if relative_residual < config.convergence_tolerance:
                break
            if newton_iteration_count >= config.newton_max_iterations:
                raise SolverDidNotConverge(f"did not converge within {config.newton_max_iterations} Newton iterations "
                                           f"(relative residual {relative_residual:.3e})")
            correction, iteration_count = self.get_newton_correction(current, plastic_history)
            krylov_iteration_count += iteration_count
            current, relative_residual = self.take_step(current, correction, relative_residual, macro_strain,
                                                        plastic_history)
            newton_iteration_count += 1
        self.previous_strain, self.previous_macro_strain = current.strain, macro_strain
        return StepResult(current.strain, current.stress, current.plastic_state, newton_iteration_count,
                          krylov_iteration_count)
