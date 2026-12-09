"""The Lippmann–Schwinger equation (lecture, section 3 and appendix B) and Spectral LS, which solves it.

A homogeneous medium C0 is loaded by a polarization where the material differs from it; the strain it causes is a
convolution with the kernel P0, one FFT on a regular lattice (apply_on_lattice). Fourier blocks hold rfftn's half
spectrum, shape (N_z, N, N//2 + 1, b, b).
"""

import numpy as np
import scipy.fft

import config
from cell import cluster_by_phase, get_clusters, get_inclusion_L, get_matrix_L, get_mesh
from material import get_algorithmic_stiffness, get_unloaded_plastic_state, radial_return
from newton import Evaluation, Solver, SolverDidNotConverge, apply_blocks, get_free_compliance, get_free_strain

## ------- Convolution on a Lattice ------- ##

def apply_on_lattice(fourier_blocks, field):
    """A translation-invariant operator (b × b blocks per frequency) on a field of b values per lattice point. Axes of
    length one are not transformed: an identity, but slow."""
    lattice_shape = (fourier_blocks.shape[0], fourier_blocks.shape[1], fourier_blocks.shape[1])
    block = fourier_blocks.shape[-1]
    axes = tuple(axis for axis in (0, 1) if lattice_shape[axis] > 1) + (2,)
    transformed_shape = tuple(lattice_shape[axis] for axis in axes)
    field_transformed = scipy.fft.rfftn(field.reshape(*lattice_shape, block), axes=axes, workers=config.thread_count)
    result_transformed = np.einsum('...ij,...j->...i', fourier_blocks, field_transformed)
    return scipy.fft.irfftn(result_transformed, s=transformed_shape, axes=axes,
                            workers=config.thread_count).reshape(-1, block)

## ------- Reference Stiffness ------- ##

def get_spectral_C0(name):
    """Spectral LS's C0, which changes its speed, not its answer: "midpoint" (L_m + L_f) / 2 (Moulinec–Suquet 1998,
    section 3.1), or "matrix"."""
    if name == "midpoint":
        return (get_matrix_L() + get_inclusion_L()) / 2
    return get_matrix_L()

## ------- The Element Kernel P0 ------- ##

def to_fourier_blocks(offset_blocks, lattice_shape):
    """Blocks by lattice offset to blocks by frequency."""
    block = offset_blocks.shape[-1]
    return np.fft.rfftn(offset_blocks.reshape(*lattice_shape, block, block), axes=(0, 1, 2))

def to_offset_blocks(transformed):
    """One operator column (6 values per frequency) back to lattice offsets."""
    lattice_shape = (transformed.shape[0], transformed.shape[1], transformed.shape[1])
    return np.fft.irfftn(transformed, s=lattice_shape, axes=(0, 1, 2)).reshape(-1, 6)

def get_direction_strain_matrix(directions):
    """B(n), shape (..., 6, 3): ε = B(n) u for a displacement varying along n."""
    n1, n2, n3 = np.moveaxis(directions, -1, 0)
    zero = np.zeros_like(n1)
    rows = [(n1, zero, zero), (zero, n2, zero), (zero, zero, n3), (n2, n1, zero), (zero, n3, n2), (n3, zero, n1)]
    return np.stack([np.stack(row, axis=-1) for row in rows], axis=-2)

def get_element_kernel(lattice_shape, C0):
    """P̂0 = B (Bᵀ C0 B)⁻¹ Bᵀ C0 per frequency (LS-4, LS-5; appendix B.1), with B = B(n):
      "Moulinec-Suquet": n = ξ / |ξ|, P̂0 = I at an even axis's highest frequency;
      "Willot" (2015, eqs. 36–41): n along w_i = sin(q_i / 2) Π_{j≠i} cos(q_j / 2), P̂0 = 0 where w = 0."""
    B, is_zero, is_highest = get_kernel_directions(lattice_shape)
    B_transposed = np.swapaxes(B, -1, -2)
    P0_transformed = B @ np.linalg.inv(B_transposed @ C0 @ B) @ B_transposed @ C0
    P0_transformed[is_zero] = 0
    if config.element_kernel == "Moulinec-Suquet":
        P0_transformed[is_highest] = np.eye(6)
    return P0_transformed

def get_kernel_directions(lattice_shape):
    """B(n) at every frequency, where the kernel is zero, and where a component is the highest."""
    frequencies = [np.fft.fftfreq(count, 1 / count) for count in lattice_shape[:2]]
    frequencies.append(np.fft.rfftfreq(lattice_shape[2], 1 / lattice_shape[2]))
    frequency_z, frequency_y, frequency_x = np.meshgrid(*frequencies, indexing="ij")
    frequencies_xyz, counts_xyz = (frequency_x, frequency_y, frequency_z), lattice_shape[::-1]
    highest = [(count % 2 == 0) & (np.abs(frequency) == count / 2)
               for frequency, count in zip(frequencies_xyz, counts_xyz)]
    if config.element_kernel == "Moulinec-Suquet":
        directions = np.stack(frequencies_xyz, axis=-1)
    else:
        half_angles = [np.pi * frequency / count for frequency, count in zip(frequencies_xyz, counts_xyz)]
        cosines = [np.where(is_highest, 0.0, np.cos(angle)) for is_highest, angle in zip(highest, half_angles)]
        directions = np.stack([np.sin(half_angles[i]) * cosines[(i + 1) % 3] * cosines[(i + 2) % 3]
                               for i in range(3)], axis=-1)
    norms = np.linalg.norm(directions, axis=-1, keepdims=True)
    is_zero = norms[..., 0] == 0     # ξ = 0, and for Willot where two or more components are the highest
    directions = np.where(is_zero[..., None], [1.0, 0.0, 0.0], directions)   # any direction: set to zero below
    B = get_direction_strain_matrix(directions / np.where(is_zero[..., None], 1.0, norms))
    return B, is_zero, highest[0] | highest[1] | highest[2]

def get_element_Gamma_columns(lattice_shape, C0):
    """Γ0 = P0 C0⁻¹ by lattice offset, one column at a time, so only a sixth of it is held."""
    B, is_zero, is_highest = get_kernel_directions(lattice_shape)
    inverse = np.linalg.inv(np.swapaxes(B, -1, -2) @ C0 @ B)
    for column in range(6):
        Gamma_transformed = (B @ (inverse @ B[..., column, :, None]))[..., 0]
        Gamma_transformed[is_zero] = 0
        if config.element_kernel == "Moulinec-Suquet":
            Gamma_transformed[is_highest] = np.linalg.inv(C0)[:, column]
        yield to_offset_blocks(Gamma_transformed)

def get_P0_transformed(lattice_shape, C0):
    """P̂0, stored complex: numpy multiplies it into the complex field faster than a real one."""
    return get_element_kernel(lattice_shape, C0).astype(complex)

## ------- Residual in Matrix Units (LS-10) ------- ##

def get_matrix_units_operator(P0_transformed, C0, matrix_L):
    """LS-10 (appendix B.3): M̂_m⁻¹ = (I − P̂0 (I − C0⁻¹ C_m))⁻¹. The residual is a strain of C0; convergence judges the
    correction an all-matrix cell would need instead, so the tolerance means the same for any C0."""
    matrix_cell_jacobian = np.eye(6) - P0_transformed @ (np.eye(6) - np.linalg.solve(C0, matrix_L))
    return np.linalg.inv(matrix_cell_jacobian)

## ------- Spectral LS ------- ##

def get_element_clusters(elements):
    """One cluster per element: Spectral LS's material states."""
    mesh = get_mesh(elements, elements)
    return get_clusters(mesh, cluster_by_phase(mesh))

class SpectralLSSolver(Solver):
    """Spectral LS: LS-7 on the elements by Newton, each correction by CG (LS-9), convergence in matrix units (LS-10).
    With stress-free components P̂0(0) = S_F C0 instead of zero (SF-4), so P0 stays a projection."""
    def __init__(self, clusters, C0, stress_free=None):
        super().__init__(clusters, clusters.cluster_count, stress_free)
        if clusters.cluster_count != clusters.mesh.element_count:
            raise ValueError("Spectral LS needs exactly one cluster per element.")
        self.C0 = get_spectral_C0(C0)
        self.P0_transformed = get_P0_transformed(clusters.mesh.element_shape, self.C0)
        self.free_compliance = get_free_compliance(self.C0, self.stress_free)
        self.P0_transformed[0, 0, 0] += self.free_compliance @ self.C0
        self.to_matrix_units = get_matrix_units_operator(self.P0_transformed, self.C0, get_matrix_L())

    def measure_residual(self, residual):
        """M_m⁻¹ r (LS-10)."""
        return apply_on_lattice(self.to_matrix_units, residual)

    def evaluate(self, strain, macro_strain, plastic_history):
        """LS-7: r = ε − ε̄ − P0 μ*, with μ* = ε − C0⁻¹ σ (LS-3)."""
        plastic_state, stress = radial_return(strain, self.clusters.materials, plastic_history)
        equivalent_eigenstrain = strain - np.linalg.solve(self.C0, stress.T).T
        free_strain = get_free_strain(self.free_compliance, self.C0, np.zeros(6), macro_strain)
        residual = strain - (macro_strain + free_strain) - apply_on_lattice(self.P0_transformed, equivalent_eigenstrain)
        return Evaluation(strain, plastic_state, stress, residual)

    def get_newton_correction(self, current, plastic_history):
        """LS-8: J v = v − P0 (D v), D = I − C0⁻¹ L_t, solved by CG in the C0 inner product, where J is symmetric
        positive definite on compatible strains (LS-9). Returns δε and the CG iterations."""
        tangent = get_algorithmic_stiffness(current.strain, self.clusters.materials, plastic_history)
        D_blocks = np.eye(6) - np.linalg.solve(self.C0, tangent)

        def inner_product(u, v):
            return np.sum((u @ self.C0) * v)

        correction = np.zeros_like(current.residual)
        linear_residual = -current.residual                       # −r − J δε, at δε = 0
        tolerance = config.krylov_tolerance * np.linalg.norm(linear_residual)
        direction = linear_residual
        residual_product = inner_product(linear_residual, linear_residual)
        max_iterations = (10 * linear_residual.size if config.cg_max_iterations is None
                          else config.cg_max_iterations)
        for iteration in range(1, max_iterations + 1):
            jacobian_direction = direction - apply_on_lattice(self.P0_transformed, apply_blocks(D_blocks, direction))
            curvature = inner_product(direction, jacobian_direction)
            if curvature <= 0:
                raise SolverDidNotConverge("CG met a direction of non-positive curvature: LS-9 needs a positive "
                                           "definite tangent, so a yielding phase needs a positive hardening modulus")
            step = residual_product / curvature
            correction += step * direction
            linear_residual = linear_residual - step * jacobian_direction   # not in place: direction may be it
            if np.linalg.norm(linear_residual) <= tolerance:
                # Projected by P0, so round-off outside the compatible strains cannot build up over Newton iterations.
                return apply_on_lattice(self.P0_transformed, correction), iteration
            next_residual_product = inner_product(linear_residual, linear_residual)
            direction = linear_residual + (next_residual_product / residual_product) * direction
            residual_product = next_residual_product
        raise SolverDidNotConverge(f"CG did not converge inside a Newton iteration within {max_iterations} "
                                   "iterations. Loosen krylov_tolerance or raise cg_max_iterations")

def get_elastic_strain_concentration(clusters, C0):
    """Each element's strain per unit macro strain in elasticity, elements × 6 × 6: the k-means features
    (Liu–Bessa–Liu 2016, section 2.2.1). Six elastic, strain-controlled Spectral LS steps."""
    materials = clusters.materials
    elastic_materials = materials._replace(yield_stress=np.full(len(materials.yield_stress), np.inf))
    solver = SpectralLSSolver(clusters._replace(materials=elastic_materials), C0, stress_free=np.zeros(6, dtype=bool))
    unloaded = get_unloaded_plastic_state(clusters.cluster_count)
    columns = []
    for unit_strain in np.eye(6):
        solver.start_over()
        columns.append(solver.solve_step(unit_strain, unloaded).strain)
    return np.stack(columns, axis=-1)
