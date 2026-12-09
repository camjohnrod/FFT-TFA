"""TFA, the baseline (transformation field analysis; lecture, appendix C, equations TFA-*).

Offline, a periodic FE model of the composite gives the influence functions E (cluster strain per unit macro strain,
TFA-1) and P (cluster strain per unit cluster eigenstrain, TFA-2, dense), from one factorization of K, cached in
code/cache/. Online, each step solves r = ε − E ε̄ − P μ(ε) = 0 (TFA-3) by Newton–GMRES.
"""

import sys
import time
import numpy as np
import scipy.sparse.linalg
import tqdm

import config
from cell import (get_cache_path, get_cached, get_geometry_parameters, get_inclusion_L, get_matrix_L, get_memory_MB,
                  get_value_per_phase)
from material import get_eigenstrain_sensitivity, radial_return, get_yielding_clusters
from newton import (Evaluation, Solver, apply_blocks, assemble_blocks, get_block_indices, get_free_compliance,
                    solve_by_gmres)

## ------- Element Matrices ------- ##

# The element's corners in natural coordinates, x fastest, as the nodes are numbered.
corner_natural_coordinates = np.array([[-1, -1, -1], [1, -1, -1], [-1, 1, -1], [1, 1, -1],
                                       [-1, -1,  1], [1, -1,  1], [-1, 1,  1], [1, 1,  1]])

def get_shape_function_derivatives(xi, eta, zeta):
    """The trilinear shape functions' derivatives in natural coordinates, one per corner."""
    corner_xi, corner_eta, corner_zeta = corner_natural_coordinates.T
    xi_bracket   = 1 + corner_xi   * xi
    eta_bracket  = 1 + corner_eta  * eta
    zeta_bracket = 1 + corner_zeta * zeta
    derivative_wrt_xi   = corner_xi   * eta_bracket * zeta_bracket / 8
    derivative_wrt_eta  = corner_eta  * xi_bracket  * zeta_bracket / 8
    derivative_wrt_zeta = corner_zeta * xi_bracket  * eta_bracket  / 8
    return derivative_wrt_xi, derivative_wrt_eta, derivative_wrt_zeta

def get_B(mesh):
    """ε = B u at the 2 × 2 × 2 Gauss points, the same for every element: (8, 6, 24)."""
    gauss_point_coordinates = corner_natural_coordinates / np.sqrt(3)
    B = np.zeros((8, 6, 24))

    for gauss_index, (xi, eta, zeta) in enumerate(gauss_point_coordinates):
        derivatives_wrt_xi, derivatives_wrt_eta, derivatives_wrt_zeta = get_shape_function_derivatives(xi, eta, zeta)
        size_z, size_y, size_x = mesh.element_size
        derivatives_wrt_x = derivatives_wrt_xi   * 2 / size_x
        derivatives_wrt_y = derivatives_wrt_eta  * 2 / size_y
        derivatives_wrt_z = derivatives_wrt_zeta * 2 / size_z

        for corner in range(8):
            column = 3 * corner
            B[gauss_index, 0, column]     = derivatives_wrt_x[corner]
            B[gauss_index, 1, column + 1] = derivatives_wrt_y[corner]
            B[gauss_index, 2, column + 2] = derivatives_wrt_z[corner]
            B[gauss_index, 3, column]     = derivatives_wrt_y[corner]
            B[gauss_index, 3, column + 1] = derivatives_wrt_x[corner]
            B[gauss_index, 4, column + 1] = derivatives_wrt_z[corner]
            B[gauss_index, 4, column + 2] = derivatives_wrt_y[corner]
            B[gauss_index, 5, column]     = derivatives_wrt_z[corner]
            B[gauss_index, 5, column + 2] = derivatives_wrt_x[corner]

    return B

def get_K_element(B, gauss_point_volume, L):
    """∫ Bᵀ L B dV by Gauss quadrature."""
    K_element = np.zeros((24, 24))
    for gauss_index in range(8):
        K_element += gauss_point_volume * B[gauss_index].T @ L @ B[gauss_index]
    return K_element

## ------- Assembly ------- ##

def get_element_dofs(mesh):
    """Each element's 24 degrees of freedom, nodes numbered as the elements, periodically."""
    z, y, x = [axis.reshape(-1, 1) for axis in np.indices(mesh.element_shape).reshape(3, -1)]
    offset_x, offset_y, offset_z = (corner_natural_coordinates.T + 1) // 2
    element_nodes = np.ravel_multi_index((z + offset_z, y + offset_y, x + offset_x), mesh.element_shape, mode="wrap")
    return (3 * element_nodes[:, :, None] + np.arange(3)).reshape(-1, 24)

class FEModel:
    """The periodic FE model of the composite and the operators of TFA-2."""
    def __init__(self, mesh):
        self.mesh = mesh
        self.dof_count = 3 * mesh.element_count
        self.B = get_B(mesh)
        self.gauss_point_volume = mesh.element_volume / 8
        self.integrated_B = self.gauss_point_volume * np.sum(self.B, axis=0)    # ∫ B dV over one element
        self.L_per_element = get_value_per_phase(get_matrix_L(), get_inclusion_L(), mesh.element_phase)
        self.element_dofs = get_element_dofs(mesh)

    def get_K(self):
        """The global stiffness K."""
        K_elements = np.array([get_K_element(self.B, self.gauss_point_volume, L) for L in self.L_per_element])
        return assemble_blocks(K_elements, self.element_dofs, self.element_dofs, (self.dof_count, self.dof_count))

    def get_F_elements(self):
        """Each element's nodal load per unit eigenstrain, ∫ Bᵀ L dV."""
        return self.integrated_B.T @ self.L_per_element

    def get_F_macro_strain(self):
        """Nodal loads per unit macro strain, −∫ Bᵀ L ε̄ dV."""
        macro_strain_columns = np.tile(np.arange(6), (self.mesh.element_count, 1))
        return -assemble_blocks(self.get_F_elements(), self.element_dofs, macro_strain_columns, (self.dof_count, 6))

    def get_F_eigenstrain(self, clusters):
        """F_μ (TFA-2): nodal loads per unit cluster eigenstrain."""
        return assemble_blocks(self.get_F_elements(), self.element_dofs, get_block_indices(clusters.element_cluster),
                               (self.dof_count, 6 * clusters.cluster_count))

    def get_cluster_averaging_operator(self, clusters):
        """A_ε (TFA-2): displacements to cluster-average strains."""
        partition_volume = self.mesh.elements_per_partition * self.mesh.element_volume
        cluster_volume = clusters.share * partition_volume
        element_blocks = self.integrated_B / cluster_volume[clusters.element_cluster, None, None]
        return assemble_blocks(element_blocks, get_block_indices(clusters.element_cluster), self.element_dofs,
                               (6 * clusters.cluster_count, self.dof_count))

## ------- Influence Functions E and P ------- ##

def get_influence_function_solver(model, clusters):
    """Factorizes K once (one node pinned against rigid translation) and returns solve(F) = A_ε K⁻¹ F."""
    dof_count = model.dof_count
    free_dofs = np.arange(3, dof_count)
    K_free = model.get_K()[free_dofs][:, free_dofs].tocsc()
    print(f"  {f'factor K ({K_free.shape[0]} DOFs)':<26}: ", end="", flush=True)
    start_time = time.perf_counter()
    K_free_factorization = scipy.sparse.linalg.splu(K_free, permc_spec=config.tfa_factorization_ordering)
    print(f"{time.perf_counter() - start_time:.1f} s")
    A = model.get_cluster_averaging_operator(clusters)

    def solve(F):
        F_free = F.tocsr()[free_dofs].tocsc()
        columns_per_solve = config.tfa_columns_per_solve
        average_strain = np.zeros((A.shape[0], F.shape[1]))
        column_batches = tqdm.tqdm(range(0, F.shape[1], columns_per_solve),
                                   desc=f"  {f'solve {F.shape[1]} load columns':<26}",
                                   bar_format="{desc}: {percentage:3.0f}% |{bar:25}| {n_fmt}/{total_fmt} batches "
                                              "[{elapsed} elapsed, {remaining} left]", file=sys.stdout)
        for first_column in column_batches:
            columns = slice(first_column, first_column + columns_per_solve)
            batch_F_free = F_free[:, columns].toarray()
            batch_displacements = np.zeros((dof_count, batch_F_free.shape[1]))
            batch_displacements[free_dofs] = K_free_factorization.solve(batch_F_free)
            average_strain[:, columns] = A @ batch_displacements
        return average_strain

    return solve

def compute_E_and_P(clusters):
    """E (TFA-1) and P (TFA-2), with the seconds and memory they took."""
    start_time, start_memory = time.perf_counter(), get_memory_MB("VmRSS")
    model = FEModel(clusters.mesh)
    solve = get_influence_function_solver(model, clusters)
    E = np.tile(np.eye(6), (clusters.cluster_count, 1)) + solve(model.get_F_macro_strain())
    P = solve(model.get_F_eigenstrain(clusters))
    return {"E": E, "P": P, "build_seconds": time.perf_counter() - start_time,
            "build_peak_MB": get_memory_MB("VmHWM") - start_memory}

## ------- Cache of E and P ------- ##

# Bump when a change alters E or P.
cache_version = 4

def get_E_and_P(clusters):
    """E and P, cached; also the (seconds, peak MB) the cache saved."""
    mesh = clusters.mesh
    elements_along_z, _, elements_per_side = mesh.element_shape
    parameters = {"cache_version": cache_version,
                  **get_geometry_parameters(),
                  "elements_per_side": elements_per_side,
                  "elements_along_z": elements_along_z,
                  "partitions_per_side": mesh.partition_shape[2],
                  "L_matrix": get_matrix_L(),
                  "L_inclusion": get_inclusion_L(),
                  "element_cluster": clusters.element_cluster}
    is_cached = get_cache_path("E_and_P", parameters).exists()
    start_time = time.perf_counter()
    arrays = get_cached("E_and_P", parameters, lambda: compute_E_and_P(clusters))
    load_seconds = time.perf_counter() - start_time
    saved = ((float(arrays["build_seconds"]) - load_seconds, float(arrays["build_peak_MB"])) if is_cached
             else (0.0, 0.0))
    # Column-major, so the yielding clusters' columns are read without a copy (apply_P_to_clusters).
    return arrays["E"], np.asfortranarray(arrays["P"]), saved

## ------- Solver ------- ##

def get_cluster_runs(clusters):
    """(first, stop) of every run of consecutive clusters in the mask."""
    edges = np.diff(np.concatenate(([0], clusters.astype(int), [0])))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))

def apply_P_to_clusters(P, cluster_field, clusters):
    """P times a field that is zero outside the given clusters, one contiguous column block per run (fancy-indexing
    P[:, columns] would copy, which costs more than the full product)."""
    product = np.zeros(P.shape[0])
    for first, stop in get_cluster_runs(clusters):
        product += P[:, 6 * first:6 * stop] @ cluster_field[first:stop].reshape(-1)
    return product.reshape(-1, 6)

class TFASolver(Solver):
    """TFA: each step starts from the exact elastic predictor E ε̄ + P μₙ, and elastic clusters are solved exactly at
    every evaluation. With stress-free components E acts on ε̄ plus the freed mean strain (SF-5)."""
    def __init__(self, clusters):
        super().__init__(clusters, clusters.cluster_count)
        self.E, self.P, self.offline_from_cache = get_E_and_P(clusters)
        self.own_P = np.array([self.P[6 * a:6 * a + 6, 6 * a:6 * a + 6] for a in range(clusters.cluster_count)])
        # SF-5: the compliance of the cell's elastic stiffness ⟨L E⟩.
        elastic_stiffness = clusters.average(clusters.materials.L @ self.E.reshape(-1, 6, 6))
        self.free_compliance = get_free_compliance(elastic_stiffness, self.stress_free)
        self.b = None                           # E ε̄, set by start_step
        self.induced_strain_history = None      # P μₙ, set by start_step

    def divergence_limit(self):
        """It starts from the exact elastic predictor, so any growth is divergence."""
        return config.tfa_divergence_limit

    def start_step(self, macro_strain, plastic_history):
        """The exact elastic predictor."""
        self.b = (self.E @ macro_strain).reshape(-1, 6)
        self.induced_strain_history = (self.P @ plastic_history.plastic_strain.reshape(-1)).reshape(-1, 6)
        return (self.b + self.induced_strain_history
                + self.get_freed_strain(self.induced_strain_history, plastic_history.plastic_strain))

    def get_freed_strain(self, induced_strain, eigenstrain):
        """SF-5: E f, f = −S_F ⟨L (b + Pμ − μ)⟩, the mean strain the cell takes in its stress-free components."""
        held_stress = apply_blocks(self.clusters.materials.L, self.b + induced_strain - eigenstrain)
        return (self.E @ (-self.free_compliance @ self.clusters.average(held_stress))).reshape(-1, 6)

    def get_induced_strain(self, plastic_state, plastic_history):
        """Pμ = Pμₙ + PΔμ, from the columns of the clusters whose μ changed."""
        eigenstrain_increment = plastic_state.plastic_strain - plastic_history.plastic_strain
        changed_clusters = np.any(eigenstrain_increment != 0, axis=1)
        if not np.any(changed_clusters):
            return self.induced_strain_history
        return self.induced_strain_history + apply_P_to_clusters(self.P, eigenstrain_increment, changed_clusters)

    def evaluate(self, strain, macro_strain, plastic_history):
        """TFA-3 less SF-5's freed strain. Elastic clusters are reset to b + Pμ (+ freed strain), which zeroes their
        residual without changing μ; a second material update catches any the reset pushed past yield."""
        materials = self.clusters.materials
        plastic_state, stress = radial_return(strain, materials, plastic_history)
        induced_strain = self.get_induced_strain(plastic_state, plastic_history)
        freed_strain = self.get_freed_strain(induced_strain, plastic_state.plastic_strain)
        yielding_clusters = get_yielding_clusters(plastic_state, plastic_history)

        strain = strain.copy()
        strain[~yielding_clusters] = (self.b[~yielding_clusters] + induced_strain[~yielding_clusters]
                                      + freed_strain[~yielding_clusters])

        plastic_state, stress = radial_return(strain, materials, plastic_history)
        if not np.array_equal(get_yielding_clusters(plastic_state, plastic_history), yielding_clusters):
            induced_strain = self.get_induced_strain(plastic_state, plastic_history)
            freed_strain = self.get_freed_strain(induced_strain, plastic_state.plastic_strain)

        return Evaluation(strain, plastic_state, stress, strain - self.b - induced_strain - freed_strain)

    def get_newton_correction(self, current, plastic_history):
        """TFA-4, TFA-5: J v = v − P (H_μ v) less the freed strain's change, by GMRES with block-Jacobi."""
        materials, average = self.clusters.materials, self.clusters.average
        sensitivity = get_eigenstrain_sensitivity(current.strain, materials, plastic_history)
        yielding_clusters = np.any(sensitivity != 0, axis=(1, 2))

        def apply_jacobian(vector):
            eigenstrain_change = apply_blocks(sensitivity, vector)
            induced_change = apply_P_to_clusters(self.P, eigenstrain_change, yielding_clusters)
            held_stress_change = apply_blocks(materials.L, induced_change - eigenstrain_change)
            freed_change = (self.E @ (-self.free_compliance @ average(held_stress_change))).reshape(-1, 6)
            return vector - induced_change - freed_change

        # J_aa = I − P_aa H_a, less the freed strain's change from a's own eigenstrain.
        cell_share = (self.clusters.share / self.clusters.partition_count)[:, None, None]
        own_blocks = (np.eye(6) - self.own_P @ sensitivity
                      + cell_share * self.E.reshape(-1, 6, 6) @ self.free_compliance @ materials.L
                      @ (self.own_P - np.eye(6)) @ sensitivity)
        inverse_blocks = np.linalg.inv(own_blocks)
        return solve_by_gmres(apply_jacobian, current.residual,
                              apply_preconditioner=lambda vector: apply_blocks(inverse_blocks, vector))
