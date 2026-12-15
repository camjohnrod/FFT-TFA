# Research log

The state of the research behind the code: what works, the goal (a paper), the findings so far and what is still
open, with dates. Nothing here is needed to use or read the code; the README and `notes/cfft_lecture.md` are.

Working: cFFT, SCA, Spectral LS and TFA on 2D and 3D cells, partitions holding both phases, k-means clusters inside
partitions, and the checks.

**Name (2026-11-23).** The method was called FFT-TFA until 2026-11-23 and is now cFFT; this log uses the new name
throughout. Runs saved before then label it FFT-TFA and no longer replot. The name is provisional: "cFFT" also names
complex FFTs (FFTPACK's CFFTF/CFFTB), so it is to be settled before the paper.

**The goal: a paper (CMAME or IJNME).** Its claim: an interaction for clustered models that is exact inside each
partition and summarizes every other partition by polynomial moments carried by one FFT, converging with the degree to
SCA's clustered equation with C0 = L_m, at a cost and memory that grow with the partitions × p², never with the clusters
squared. TFA, SCA, Spectral LS and cFFT become one family with three dials: the material states, the inclusion's
polarization and the degree. Shown so far: convergence with the degree (the cut laminate is exact from degree 5), local
fields about 2–3× faster than Spectral LS at equal error in 2D, less memory than TFA and SCA. Not yet: macroscopic
stress beats Spectral LS only at moderate accuracy in 2D, and not on a single 3D sphere; the reference is Spectral LS
itself; 3D with many inclusions, where cFFT should win, has only a first small test (below).

**Direction (2026-11-13).** The claim narrows to two points: *SCA at scale*, SCA's clustered equation with 10⁴–10⁵
clusters, which dense SCA cannot store; and *no training*, each partition's phase parts as its clusters
(`matrix_clusters = inclusion_clusters = 1`), with no k-means and no offline solves. The examples are 3D only (random
spheres), 2D staying for checks and teaching. Proposed: the voxel image is the problem, and the reference is Spectral LS
on that same image, exact for it, so every method's error is its model's alone. The baseline is SCA as published, with
its self-consistent C0; SCA with C0 = L_m is cFFT's own equation solved densely, not a competitor. First result
(32³ image, 16 spheres at 25 %, glass/PA, tension then shear, rms σ̄11 against the same image): cFFT with k-means at
8³ partitions 1.5 % in 11 s online; with no training at 8³ 4.7 % in 6 s and 0.2 s offline; self-consistent SCA at
512 + 512 clusters 5.6 % in 63 s online and 88 s offline; Spectral LS on a 16³ image 8.0 % in 6.5 s. At 32³ the exact
solve takes only 59 s; 64³ is where the advantage has to show. In order:

**Findings (2026-11-14): plasticity limits every clustered method.** On Schneider 2019's §5.3 setting (100 fibers at
50 %, glass/PA, transverse to 2.5 %) under uniaxial stress (`unloaded_directions = "free"`, new that day), against a
1024² Spectral LS reference, the σ̄11 error at the end of the path was 36 / 13.9 / 4.4 % for Spectral LS on 64² /
128² / 256²; 9.1 % (32²) and 4.8 % (64²) for cFFT with 16 k-means matrix clusters per partition, about level with
Spectral LS at equal online time; 12.3 % for self-consistent SCA at 256 + 256 (Schneider reports 22.9 % at 32 + 32,
ours 30 %). Without training (one cluster per phase part) cFFT's elastic step is 20–100× more accurate than Spectral
LS on the same grid (0.72 / 0.15 / 0.02 % at 64² / 128² / 256²), but at the end of the path it loses at equal time
(21.5 / 12.3 / 5.9 %). The error is one plastic state per cluster: the plastic strain covers most of the matrix with
steep gradients (90 % of it in 57 % of the matrix), so no placement of clusters gains much (allocating them by k-means
misfit: under 0.4 points; SCA's cell-wide clusters on the same equation: about 2×, which is the cost of keeping clusters
inside partitions). Under strain control the same runs looked far better, since the mostly elastic mean stress dilutes
the plastic error. Rejected as directions (2026-11-15): cFFT as a geometry-aware coarse FFT solver
(composite-voxel framing), cFFT as a preconditioner for the element-level solve, and richer (linear) plastic states
per cluster (convoluted, and not specific to cFFT). Wanted: a new solver. Open.

**Findings (2026-11-15): cFFT refined to 128² partitions, and SCA with C0 = L_m.** The same setting, on the 512²
clustered mesh against the 1024² reference, tensor-norm error at the end of the path. cFFT with 8 k-means matrix
clusters per partition at degree 3: 31.6 / 24.2 / 15.6 / 11.9 / 7.2 / 2.7 % on 4² to 128² partitions, in 0.4 to 208 s
online and 44 to 74 s offline; its online memory, 286 MB at 64² and 959 MB at 128² (the degree-3 moment kernels), is
above Spectral LS 256²'s 183 MB. Spectral LS on 64² / 128² / 256²: 36.3 / 13.9 / 4.4 % in 3.8 / 17 / 82 s. SCA on 8 to
512 clusters: self-consistent 42 → 12.3 % in 0.2 to 16 s; with C0 = L_m 37 → 17.1 % in 0.1 to 2.9 s. cFFT leads
Spectral LS at equal online time below about 30 s and ties it beyond; with the offline time counted, Spectral LS leads
on a single load path. SCA with C0 = L_m is the fastest below 1 s and level with cFFT near 3 s; at equal cluster
count it is about 1.4× more accurate than cFFT (cell-wide clusters against clusters inside partitions), but it
converges slowly in its clusters (37 → 17 % for 64 times the clusters) while D grows with their square. Its error is
soft over the first, elastic steps (−0.5 %, as the Hashin–Shtrikman bound with C0 = L_m predicts), then grows stiff in
proportion to the plastic flow and passes the self-consistent C0's after about step 16 of 25: a C0 that follows the
matrix's softening slows the stiff plastic error.

**Direction (2026-11-15).** The paper: cFFT as SCA's clustered equation at scale (10⁴–10⁵ clusters, cost and
memory in partitions × p², converging with the degree), with the error analysis as its second half (the
Hashin–Shtrikman / Galerkin reading, the error split by assumption, and the cancellation behind clustered models'
accuracy). The examples show where cFFT's advantages matter, with the scope stated and Schneider's case as the
stated limit, not hidden. 2D first: Schneider's glass/PA fibers in uniaxial stress at a lower fiber fraction (35 %;
his §6 sees clustered methods suited to lower filler fractions), at 1 % and 2.5 % strain, the full map of fraction ×
strain shown; cFFT with k-means clusters and untrained (one cluster per phase part), both at degree 2. Then 3D
random spheres. A self-consistent C0 for cFFT was considered and not pursued: it would put the matrix under A2, need
increments and repeated solves, and SCA's own numbers show no gain at equal time. Parked for a later paper: adaptive
clustering (start untrained, split clusters where the plastic strain jumps, as Ferreira et al. 2022 do for SCA; for
cFFT a split changes only its partition's corrections, not the moment kernels).

**Findings (2026-11-15, later): material states, not the interaction, limit plasticity.** On the 35 % fibers (1 %
then γ12 1 %, uniaxial stress, 1024² reference), error against the number of material states: in the elastic step
the methods differ by how they see the geometry (untrained cFFT about 20× better than Spectral LS per state);
after yield cFFT, k-means or untrained, lies on Spectral LS's line, so states inside partitions are worth no more
than voxels, while SCA's cell-wide clusters are about 10× better per state at a few hundred. The rates differ: about
0.7 for voxels, 0.4–0.5 for clusters inside partitions, and 0.25–0.35 for cell-wide clusters, falling as they are
refined. Cell-wide clusters for cFFT were estimated and dropped: memory stays under 1 GB, but 256–4096 clusters
fragment into 41k–111k parts per partition lattice, and cFFT's cost grows with the parts, 3–4× more than today's
clusters for the same accuracy. Nested (bisecting) k-means against plain, for SCA with C0 = L_m on cell-wide
clusters: about 15 % more error at equal count (7.03 → 8.22 % at 256, 4.99 → 5.71 % at 1024), the same rate, and
clustering in 4.6 / 6.4 s instead of 65 / 915 s; added as `k_means_method`. Rerun of the 35 % case with nested clusters: cFFT within 1–3 % of plain but no faster offline (its
k-means runs per small part, and the elastic features dominate), SCA's offline about halved; the default stays
"plain".

**Findings (2026-11-15, evening): the 2D fiber example, and contrast.** 35 % fibers, 1 % then γ12 1 %, uniaxial
stress, plain k-means, 1024² references. Contrast 34 (glass/PA) against 90 (a provisional hot glass/PA: the matrix's
E, yield stress and hardening scaled by 0.8 / 2.1, so only the contrast changes): Spectral LS's errors after yield
grew 5–7 % (its elastic error 20 %) and its online time 25–30 % (CG iterations +56 %); cFFT's errors grew 7 % and
its time 0–4 %. At equal online time cFFT with k-means leads by about 1.8× at 1 % with contrast 34 and 2.2× with
contrast 90, and is about level with Spectral LS after the shear at both; untrained cFFT trails both. Contrast is
a weak lever: it slows Spectral LS, but cFFT's plastic error grows as much. Conclusion for the paper's 2D fiber
example: report it as it is, about 2× online at moderate plasticity and level under strong plastic flow, offline
amortized over load paths, explained by the error against material states. Open: whether cFFT's online cost per
material state can be cut in a way that stays fair to every method (each iteration multiplies 6p × 6p blocks per
partition frequency; the kernels' symmetry could halve that, but an optimization only cFFT gets invites an equally
optimized Spectral LS). 3D, where Spectral LS's cost grows fastest, remains the most likely place for a clear time
result.

**Findings (2026-11-16): elasticity, and measuring errors without cancellation.** Elastic hot glass/PA (contrast 90),
35 % fibers, 1 % then γ12 1 %, uniaxial stress. Against a 1024² reference, untrained cFFT on a 256² clustered mesh
went −1.9, −0.7, +0.003, +0.4 % at 16² to 128² partitions: against its own mesh (Spectral LS 256²) it was soft and
monotone (−3.5 → −1.2 %), as HS-3 says, while that mesh was +1.7 % stiff against the reference; the near-zero at 64²
was the two cancelling. With the clustered mesh equal to the reference (1024², the image is the problem), errors are
the model's alone: degrees 1 and 2 soft and monotone in tension and shear (degree 1 at 64²: −0.55 / −0.98 % in 7.5 s,
against Spectral LS 256²'s +1.69 / +1.53 % in 50 s); degree 1 as accurate as degree 2 at half the cost; degree 0 errs
stiff in tension (+0.8 %) from 32² on, its far field outweighing the clustering, and −7 % in shear at 16². Errors level
off near −0.3 % (tension) and −0.5 % (shear) from 128² to 256² partitions at degrees 1 and 2, cause not yet confirmed
(likely one polarization per inclusion part). k-means and untrained cFFT give identical elastic answers (the
matrix carries no polarization). A conforming FE reference would not remove the cancellation (every voxel method then
carries a staircase error); it answers a different question (absolute accuracy). Self-consistent SCA's fit gave an
indefinite C0 at the elastic shear step: the cell's volume change there was 0.4 % of the shear, from the random cell's
anisotropy, too little to fit λ to but above the round-off threshold. A relative threshold (0.05) was tried and
dropped: under uniaxial stress the plastically flowing cell is nearly incompressible, so its volume change is just as
small while λ still reflects a bulk response, and the threshold changed SCA there. Instead, only when the fit comes
out indefinite, λ keeps its last value and μ is fitted alone (as under pure shear); everywhere else SC-3 is unchanged. C0 at the midpoint for cFFT was considered: SCA's two C0 already show it
(between the phases: +4.4 → +1.5 % stiff; C0 = L_m: −2.6 → −1.0 % soft), so a midpoint would lose the sign and the
monotone convergence and put the matrix under A2.

**Findings (2026-11-17): in elasticity the error is A2, not the far field.** Tried: a degree-free cFFT whose
residual uses the exact clustered interaction (each cluster's polarization on its elements, Γ0 by one FFT on the
element grid, averaged over each cluster: cFFT at full degree, or SCA with C0 = L_m on clusters inside partitions),
while the Newton correction uses today's partition operator, so the degree sets only the speed. A prototype outside the
repository: on check.py's problems with an elastic matrix (contrast 100) it converges to cFFT at full degree and to
SCA with C0 = L_m (1e-9), and to the cut laminate's exact solution. As a fixed point (exact residual, cheap Jacobian)
it contracts only 0.69 per iteration at degree 0 and 0.38 at degree 1; as flexible GMRES on the exact Jacobian,
preconditioned by a loose solve (1e-1) with today's degree-1 operator, it takes 12–18 element-grid FFT pairs per step.
On a 256² image of the 35 % fibers (uniaxial stress, untrained, 16² to 128² partitions, contrast 34 and 90) Spectral LS
on the same image took 53–86, rising with contrast, while this stayed flat. But the far field (A4: today's degree 1
against the exact clustered answer) was only 0.0–0.7 % of a 1–5 % error (degree 2: at most 0.15 %), and it often
offsets part of A2, so today's degree 1 is usually closer to the image's answer than the exact clustered one. A2 (one
polarization per inclusion part) is nearly all of the elastic error and converges slowly as the partitions halve
(3.1 → 2.1 → 1.45 → 1.0 %, contrast 34, tension). This confirms 2026-11-16's "likely" cause, on a 256² image. The
exact-residual solver stays useful as a diagnostic, since it isolates A2; the lever for elastic accuracy is a richer
inclusion polarization.

**Paused (2026-12-09): exact neighbours at degree 0 against the degree.** The advisor's idea for one simple lever:
the corrections reach r partitions away (exact neighbours), every partition beyond through its mean. A prototype
(outside the repository, deleted for the cleanup; `reach` before commit 2fea144 is the same idea) passed its checks
(full reach equal to the element-level operator to 1e-15, mutations caught). Partial elastic results, 35 % fibers on a
256² image, glass/PA elastic, uniaxial stress, against Spectral LS on the same image, error at tension / shear: 32²
partitions, degree 1 1.9 / 2.3 % against reach 1 3.0 / 3.3 % and reach 2 2.3 / 2.7 %; 64², degree 1 1.3 / 1.5 % against
reach 2 1.8 / 2.1 %, degree 1 also faster online and storing 4–10× less. Degree 0 at reach 0 looked best in tension
(0.17 % at 64²) only by the stiff neighbour error offsetting A2; reach 1 removes it (2.1 %). Not yet run: the exact
clustered answers (to split off the far field's error) and the plastic problem. Open.

**Findings (2026-12-14): 3D, 16 random spheres, elastic.** 16 spheres at 25 % (`"16 spheres"`), hot glass/PA
elastic (contrast 90), transverse to 1 % then γ12 1 %, uniaxial stress, untrained cFFT (one cluster per phase part),
the reference Spectral LS on the clustered image itself. Partitions divide the image, are at most half a sphere across
and at least 3 elements across (so degree 2 is complete along each axis). On 64³ (20 elements per diameter) every cFFT
error is soft, and degree 2 is softer than degree 1 at every partition size (σ̄11 at 1 %: −2.59 against −2.03 % at
8³, −1.69 against −1.41 % at 32³): degree 1's far field errs stiff and hides part of the soft error of one
polarization per inclusion part (A2). 4³ partitions (0.8 of a diameter) looked better than 8³ by the same offset.
Spectral LS on 16³ to 48³: +9.5 to +0.97 %, crossing cFFT near 40 s. On 96³ (30 elements per diameter, degree 1):
cFFT 1.28, 1.24, 1.05, 0.94, 0.94 % on 8³ to 32³ partitions in 1.2 to 71 s online (4–8 s offline, at most 328 MB
online); Spectral LS 10.6, 6.4, 3.7, 2.0, 1.02 % on 16³ to 64³ in 3.4 to 196 s (741 MB at 64³); the reference took
878 s. cFFT leads along the whole curve: 1.28 % in 1.2 s against 2.0 % in 87 s, 0.94 % in 28 s against 1.02 % in
196 s. Against the finer image Spectral LS errs more at each resolution, while cFFT erred less on the same partitions
than on 64³ (8³: 1.28 against 2.03 %), cause not known (degree 2 on 96³ would show whether the far field's offset
grew). From 24³ to 32³ cFFT no longer improves: the floor of one polarization per inclusion part, as in 2D
(2026-11-17). Scale: 32³ partitions hold 37,759 clusters in 328 MB online, where SCA's D on as many clusters would be
(6 × 37,759)² doubles, about 410 GB.

**Proposed (2026-12-14): resolution where the polarization lives.** With C0 = L_m only the inclusions and the yielded
matrix carry polarization, so elastic matrix clusters are exact whatever their size. Both limits found so far, one
polarization per inclusion part in elasticity and one plastic state per cluster in plasticity, are a state held uniform
where the polarization lives. Proposed: resolve states only there. A partition whose matrix yields takes one state per
element (every such partition has the same correction block, the element kernel being translation invariant, so one
block serves them all); inclusion parts take a richer polarization (linear, say). With nothing refined this is today's
untrained cFFT; with everything refined at full degree, the element-level solution. The plastic half fails its cost
test (findings below: most partitions hold yielded elements); the inclusion half is untested: a linear inclusion
polarization on the elastic spheres, where the matrix carries no error, so the comparison is free of the cancellation
that confounded the polynomial fiber polarization of 2026-11-03 (its matrix clusters carried a stiff error of their
own). A use case to weigh: cells that change from point to point (injection-molded short-fiber parts, whose fiber
orientation and fraction vary through the part), where no training pays back. Open.

**Findings (2026-12-14, later): 3D spheres in plasticity.** The same cell and path on 96³ with glass/PA, hot (contrast
90, the matrix yielding), against Spectral LS on the image (1845 s). Untrained cFFT on 8³ to 32³ partitions: 8.84,
6.09, 4.80, 3.32, 2.44 % at 1 % strain and 12.7 to 3.4 % after the shear, in 1.3 to 91 s; Spectral LS on 16³ to 64³:
10.3 to 0.91 % and 9.8 to 0.72 %, in 4.8 to 424 s. cFFT leads at 1 % down to about 2.4 % (about 2× at moderate
accuracy: 4.8 % in 10 s against 6.0 % in 17.5 s), and ties or trails after the shear. Its elastic error is soft
(−1 %), its plastic one stiff (+2.4 to +8.8 % at 1 %): one plastic state per partition's matrix part yields too
little. That error falls about in proportion to the partition size (observed order 0.8; Spectral LS's 1.2–1.3 against
its own image). With four k-means matrix clusters per partition, errors fall by a quarter to a third (1.65 % at 32³)
at about twice the online time and about 200 s offline per entry (the six elastic feature solves, computed again in
each entry's process); at equal time the line barely moves. At equal plastic states cFFT untrained, cFFT with k-means
and Spectral LS agree (16,539 k-means states 3.54 % against 16,965 untrained 3.32 %; 116,840 states 1.65 % against
Spectral LS's 110,592 1.76 %): after yield a state inside a partition is worth a voxel, as in 2D (2026-11-15), and costs
about as much online. The reference's plastic field: at 1 %, 33 % of the matrix yields and 19 % of it holds 90 % of
the plastic strain; after the shear 65 % and 37 %. Partitions holding a yielded element: 95, 82, 71, 58, 50 % at 8³ to
32³ (100 to 81 % after the shear); those holding the elements with 90 % of the plastic strain cover 87, 54, 34 % of the
matrix at 8³, 16³, 32³. Extrapolating two solutions in the partition size (order 1) brings cFFT 8³ with 16³ to 0.8 %
and 1.0 % in 11.5 s, but Spectral LS extrapolates as well (16³ with 32³: 0.2–0.5 % with the right order, 2.8 % with a
wrong one): a device for every method, not cFFT's. Open: whether clusters placed by the plastic field itself beat a
voxel per state. The test: cluster each partition's matrix part by the reference's plastic strain (the best placement)
and solve once; if even that lies on Spectral LS's line, adaptive clusters cannot help and plasticity is a stated
limit.

**Tried and set aside** (not to redo without a new reason):
- For cFFT, one fiber part per fiber in each partition: stiffer and less accurate.
- One state per element in the partitions whose matrix yields, 2026-12-14: on the 3D spheres half to all partitions
  hold a yielded element, so it would cost as much as a full solve. Also considered: one plastic state shared by
  clusters across the cell (SCA-like groups) with the interaction kept local; it makes the plastic field coarser inside
  each partition, where the error is, and saves only the cheap material update.
- A per-partition block-Jacobi preconditioner: fewer GMRES iterations, slower overall.
- A degree-free cFFT, its residual by the exact clustered interaction on the element grid and its correction by
  today's operator, 2026-11-17 (findings above): correct and fast against Spectral LS, but it removes only the far
  field's error, a small share of the elastic error, at 5–20× today's cost on coarse partitions and with fields on the
  element grid.
- Removing the exact corrections inside each partition: polynomials cannot follow the sharp near field, 14–68 % off at
  practical partition sizes.
- Polarization shapes from the elastic strain concentration, plus one polarization per cluster: needs offline
  fine-mesh solves, and a near/far split of the interaction to be fast. Wanted instead: a richer polarization that
  needs neither ("Inclusion polarization" below).
- Building cFFT's interaction by applying Γ0 to each cluster's or polynomial's unit polarization (as SCA's D is
  built), 2026-11-12: 2–6× the time and memory in 3D of grouping element pairs by offset; it wins only past about 36
  clusters in a partition, which is SCA's case.
- A C0 stiffer than every phase, 2026-11-13 (lecture, section 4): every error part stiff, but 8–25 times less
  accurate and 2–3 times slower; the setting was removed.
- Cell-wide k-means for cFFT and TFA: it fragments into many parts per partition, and cFFT's cost grows with
  the parts (re-estimated 2026-11-15 with the polynomial far field: 3–4× the cost of today's clusters at equal
  accuracy).
- SCA's residual in total form with a self-consistent C0, 2026-11-12: C0 then moves the whole solution, the fit has no
  root and the loop runs away; hence SC-1 in increments.
- An adaptive Krylov tolerance (Eisenstat–Walker-type forcing, η_k = 0.9 (ρ_k/ρ_{k−1})², capped, safeguarded), the
  same rule for every method, 2026-11-18: not neutral between GMRES and CG, so `krylov_tolerance` stays fixed at
  1e-2. On 100 fibers at 35 % (256², one thread; cFFT 32² degree 1, SCA 32 + 32 self-consistent, Spectral LS 128²,
  TFA 8² m=4), online time against fixed 1e-2 with the cap at 1e-2: elastic, cFFT −33 %, SCA −20 %, Spectral LS
  −18 %, TFA unchanged (its elastic predictor needs no Newton step); plastic (glass/PA, uniaxial stress), cFFT
  −6 %, SCA −4 %, TFA −13 %, but Spectral LS +7 % (15 % more CG iterations: unrestarted CG pays for tight late solves,
  and its rule follows LS-10's measure while CG stops on the raw residual). Fixed 1e-1 is Spectral LS's best plastic
  setting and the others' worst. Answers moved by under 3e-6. The line search never backtracked in any of these runs,
  plastic included, so its parameters were left alone.
- Removed in the cleanups (git tags `pre-cleanup`, `pre-cleanup-2`, `pre-cleanup-3`, `pre-cleanup-4`): fixed-point
  solvers, FFT-preconditioned TFA, the FE kernel for P0, the coarse LS lattice, CP (the earlier method), the Fourier
  preconditioner, softening, cFFT's truncation to neighbouring partitions (`reach`); and on 2026-12-09, for a
  lighter teaching code, nested k-means, the per-component error table and figure, the field profiles and
  `run.py cache`.

1. **Literature.** The scheme is the precorrected-FFT idea (and kin of the fast multipole method and particle–mesh
   Ewald) applied to clusters. Find and read, cover to cover, those methods' foundational papers and any use of them for
   SCA, TFA or LS homogenization, before claiming anything new. The cheapest step, and it decides the paper's framing.
   Read so far (2026-11-13, cover to cover):
   - Zhang, Tang, Yu, Zhu & Liu, Comput. Mech. 64 (2019) 351–364: the closest prior art. SCA's interaction tensors
     from a coarse grid of cells, the cell-averaged Green operator weighted by each cluster's share of a cell (cFFT's
     degree 0), but inside a cell only each voxel with itself (no exact near field), cell-wide clusters and a dense D
     (only its offline build is faster). Coarser cells answered stiffer. cFFT must cite it and state what it adds:
     clusters inside partitions (no dense D, one FFT), exact corrections, moments converging to the exact equation.
   - Ferreira, Andrade Pires & Bessa, CMAME 2022: adaptive SCA (split clusters where the plastic strain jumps,
     during the solve). Nothing new on C0 (Liu's self-consistent fit). Updating D dominated their adaptivity's cost,
     which cFFT's partition-local interaction would avoid.
   - Gierden, Waimann, Svendsen & Reese, CMAME 2021: reduced Fourier modes chosen from the phase map's spectrum; a
     different reduction (the material law still at every voxel), to cite in an FFT framing.
   No paper read gives a principled C0; Zhang et al. choose it arbitrarily, the others fit it self-consistently. To
   read: Wulfinghoff, Cavaliere & Reese, CMAME 330 (2018), and Nie, Cheng et al., Comput. Mech. 64 (2019), the
   variational (Hashin–Shtrikman, complementary energy) clustered methods.
   - **The variational framework** (read 2026-11-13: Brisard & Dormieux 2010 and 2012, Schneider 2019 §2–4). The
     clustered equation is the Galerkin discretization of the Hashin–Shtrikman weak form with the polarization
     constant per cluster, the internal variables included (Schneider §2.2, §4): one state per cluster is the Galerkin
     space, not a further approximation. It has a unique solution for any positive-definite C0 and converges on
     cluster refinement, in plasticity with hardening too (Schneider eq. 3.9, a Céa-type bound). A *bound* on the
     energy needs C0 on one side of every phase and the exactly averaged Green operator (Brisard); then refinement on
     nested spaces is monotone. For cFFT against Spectral LS on the same voxel grid that holds in elasticity with
     C0 = L_m: the elastic step of every C0 = L_m entry of the 64³ spheres run is soft and monotone in partitions and
     clusters, while self-consistent SCA and coarse Spectral LS are stiff. In plasticity C0 = L_m lies above the
     matrix's plastic tangent, so the functional is no longer one-sided: convergent but unsigned, which is the stiff
     matrix part the decomposition found. The far field at finite degree adds a consistency error on top (Strang),
     exact at full degree. This is the theory the lecture should be written against; see the error decomposition
     (step 5) and the "clusters and degree" question in the status.
2. **Error measure.** Done 2026-11-13: the macroscopic error is the relative tensor norm ‖Σ − Σ_ref‖ / ‖Σ_ref‖
   (shears counted twice), Schneider 2019's eq. (5.1) extended to the whole tensor, reported at the first (elastic)
   step and at every turning point away from zero strain (at zero strain Σ_ref is only the residual stress); the
   error-against-time plot draws one panel per such turning point. It replaced the per-component rms, which depends on
   the axes and inflates small components; that stays in `summary.txt` and `macro_stress_error.png` to show where an
   error comes from. The rms figures quoted elsewhere in this log predate it.
3. **A modern element kernel.** Done 2026-11-12: `element_kernel` in `config.py` chooses Willot 2015's rotated
   staggered grid (the default) or Moulinec–Suquet's, for every LS method and the reference alike. Willot's is the
   standard alternative (Schneider 2021's review, §2.5) and equals trilinear hexahedra with one Gauss point (TFA's
   have eight). On config.py's 100 fibers (glass/PA, biaxial cyclic), against the two kernels' common limit
   (Richardson from 128², 256², 512²; the two limits agree to 0.03 %), Spectral LS's rms macroscopic error was 4.8,
   1.6, 0.47, 0.13 % at 64², 128², 256², 512² with Willot's and 5.3, 1.9, 0.62, 0.21 % with Moulinec–Suquet's, at
   the same iterations and time, with far less ringing near interfaces. cFFT barely moved (1.11 against 1.14 % on
   32² partitions): its error is the clustered model's. The old 512² Moulinec–Suquet reference is itself 0.2 % from
   the limit, which a paper's error tables must not ignore. To do: the same comparison in 3D.
4. **Gold-standard reference.** A full-field FE solution on a conforming (body-fitted) mesh with plasticity at the Gauss
   points (a gmsh mesh, our own solver reusing `material.py`), in generalized plane strain for z-constant cells, since
   their loads include ε33, with a convergence study showing its own error is well below the errors compared. Until
   then the reference is Spectral LS on a fine voxel mesh, which shares every method's staircase geometry and kernel and
   favours Spectral LS, which converges to it.
5. **Error decomposition.** Derive the exact relation between TFA's P and the LS operator, and split cFFT's error
   into its parts: one eigenstrain per cluster (stiff, shared with TFA: TFA against the reference), the inclusion's
   polarization uniform per cluster (soft: cFFT at full degree against TFA), the far-field summary (cFFT against
   itself at full degree) and the element kernel against TFA's FE. The stiff and soft parts cancel in part, so a method
   measured only against the reference can look better than its interaction is: the paper shows that. **Measured for
   cFFT** (lecture, section 10): with C0 = L_m the inclusion part errs soft, the matrix part and the far field stiff,
   and they add up. A C0 stiffer than every phase makes every part err stiff, but was 8–25 times less accurate and
   2–3 times slower (lecture, section 4), so C0 = L_m stays. For SCA: with C0 = L_m, SCA
   and cFFT err soft in elasticity and stiff once the matrix yields, and fewer fiber clusters look better only
   after yield; with SCA's self-consistent C0 both parts are stiff and add up. Neither SCA paper (Liu–Bessa–Liu 2016,
   Schneider 2019) separates the parts. Plan: SCA against TFA on the same cell-wide clusters (the soft part), TFA
   against the reference (the stiff part), on the elastic step first (where the stiff part is absent) and then along
   the path, for SCA and cFFT alike; the kernel difference between TFA's FE and the LS kernel must be told apart
   from the soft part.
6. **Cost at equal accuracy, in 3D.** Online time against error for each method, in 2D and 3D, on many inclusions: the
   `"random spheres"` shape (done), and `get_correction_blocks` built a batch of partitions at a time (done, "Memory"
   below). Spectral LS
   over a range of resolutions answers "why not a full-field solve?"; TFA and SCA (with C0 = L_m) on the same clusters
   isolate the interaction. An FFT on n lattice points costs about n log n, with n the elements for Spectral LS and the
   partitions for cFFT, so Spectral LS on a mesh as coarse as cFFT's partitions costs about as much per
   iteration: the two differ in accuracy, cFFT seeing the fine geometry through each partition's clusters and its
   corrections. Also: offline cost reported apart, the number of load paths after which a method's offline cost pays
   off, and load paths other than the one the clusters were built from. **Memory** (proposed): a short discussion with a table of what each method stores, by formula and counted for the examples (TFA and
   SCA dense in the clusters, cFFT partitions × p², Spectral LS a few fields per element with Γ̂0 evaluated on the
   fly as production codes do), not a measured comparison: a measured one would have to count a leaner Spectral LS than
   ours, which stores several 6 × 6 arrays per element.

The paper's examples (before the 2026-11-13 direction above, which keeps only the 3D ones): the cut laminate (an exact
solution, so the interaction's error alone), random fibers in 2D (error against cost, field maps), random spheres in 3D.
SCA (`sca_model.py`, lecture appendix E), with C0 = L_m or self-consistent, is there to show where cFFT is worth it. Open: on 2D transverse tension of config.py's 100 fibers,
SCA with C0 = L_m matched cFFT down to moderate accuracy, and both owe part of their accuracy to a soft error (the
cluster-uniform polarization) cancelling a stiff one (one eigenstrain per cluster); steps 2 and 5 are how to judge
methods without relying on that cancellation, and 3D is where cFFT's case is expected.
Undecided: whether the inclusion polarization below is fixed first or reported as a limitation (proposed: reported); the
journal (CMAME
would want an error estimate for the far field in the degree, which might also explain the floor far away, lecture
section 10).

Open for cFFT (the lecture's section 10):

- **Far field by polynomial moments:** the interaction converges with the degree to the exact clustered equation, so
  refining the partitions pays off (100 fibers, 32² partitions: 1.25 % against 512² Spectral LS at degree 4), and the
  cut laminate is exact once the degree spans a partition's elements in x. Partitions about an inclusion across need a
  high degree, since the sharp near field then reaches past a partition. Open: the kernels' memory grows with the
  square of the polynomials (in 3D, 10 at degree 2 and 20 at degree 3); halving it by their symmetry, or keeping only
  pairs of total degree up to the degree, are untried.
- **Inclusion polarization:** one polarization per inclusion cluster; σ33 along z-invariant fibers runs low. Splitting a
  partition's fiber part by fiber makes cFFT stiffer and less accurate, with the exact interaction too: with the
  matrix as C0, a coarser fiber polarization errs soft (Brisard–Dormieux 2010's Hashin–Shtrikman bound), offsetting the
  stiff error of one eigenstrain per matrix cluster, which dominates. To do: refine the matrix clusters until refining
  the fiber helps, so that accuracy does not rest on the two cancelling. Wanted: a richer inclusion polarization that
  works for any geometry, needs no offline solve and keeps one interaction operator.
- **Material states:** how cFFT's and TFA's accuracy and cost change with the number of clusters; with clusters of a
  few elements the clustered model can have several solutions (TFA too).
- **Memory:** online, cFFT stores the moment kernels, (6p)² numbers per frequency of the partition lattice with p
  the polynomials of its degree, and one 6 × 6 correction block per pair of clusters in the same partition, so its
  memory grows with the partitions times p² and with the square of the clusters per partition, not with the elements.
  Offline, `get_correction_blocks` cross-correlates every partition's clusters with one of its clusters at a time,
  holding about 2³ × the elements × the most clusters in a partition numbers, which in 3D with k-means can still exceed
  a Spectral LS solve of the whole load path. Done 2026-11-17: they are built a batch of partitions at a time
  (`cfft_pair_count_elements`), and the element kernel Γ0, which held whole was the largest offline array (36
  numbers per element, about 1 GB at 1024²), one column at a time; tracemalloc peaks of `get_interaction` at 512²
  (degree 1, one cluster per phase part) fell from 244 / 278 MB to 72 / 86 MB at 16² / 64² partitions, and the
  operators agree with the old ones to 1e-15. The same two ideas, for fairness, in the other methods: SCA assembles
  D one polarization column at a time from a real Γ̂0 (512², C0 = L_m: 296 → 91 MB; self-consistent 687 → 361 MB;
  about 7 % more offline time at 128 clusters, as cFFT's columns cost it 14–42 %); Spectral LS builds P̂0 directly
  in Fourier space instead of through the 36-number real-space field (offline 0.73 → 0.44 s, peak unchanged at
  229 MB, set by LS-10's operator beside the P̂0 it keeps). P̂0 stays complex, although real: a real kernel times the
  complex field is about 35 % slower in numpy, which would cost Spectral LS online time. A fairness pass the same
  day found TFA alone without the block-Jacobi preconditioner cFFT and SCA have; with it (I − P_aa H_a), on 100
  fibers at 35 %, glass/PA, 128², 576 clusters, GMRES iterations fell 10 % and the online time stayed within 1 %.
  Left as they are, by design: TFA's elastic predictor and stricter divergence limit, the Spectral LS reference,
  online time alone on the error-against-time plot, Spectral LS's complex kernels. Every k-means setting also needs six elastic
  Spectral LS solves on the elements, the floor of its offline memory.

Later: a reference stiffness for cFFT that follows plastic softening (needed for a perfectly plastic phase), and the
consistent kernel (the exact partition average).

Field errors against the reference are not computed yet (macroscopic errors are). A measure fair across meshes of
different resolution is not settled: candidates are block averages at a scale every mesh resolves (on points chosen by
the reference's phases alone), and element errors on the fine grid split into elements whose phase matches the
reference's and elements whose phase does not.

## Measurements behind the lecture (moved from it, 2026-11-15)

The lecture states these qualitatively; the numbers, as they were measured (several on older code, before the
self-consistent SCA fitted two Lamé constants), are kept here.

- **C0 above every phase (lecture, section 4).** Measured on 100 glass fibers in PA (contrast 34), biaxial cyclic, degree 3: stiff at every step, but 8–25 times further from Spectral LS on the same mesh than with $\mathbf L_M$ (62 % against 2.5 % rms in σ̄11 with 4² partitions, 6.3 % against 0.81 % with 32²), and 2–3 times slower, since the Jacobian is positive only by about $\mathbf L_T/\mathbf C_0$; a far field below degree 3 can even leave a step without a solution.
- **The elastic bound in practice (lecture, 5.1).** Measured (16 spheres at 25 %, glass/PA, 64³ elements, the first load step, $\bar\varepsilon_{11}=0.08\,\%$; $\bar{\boldsymbol\varepsilon}^{\mathsf T}\Delta\bar{\boldsymbol\sigma}$ against Spectral LS on the same mesh, and $\Delta\bar\sigma_{11}/\bar\sigma_{11}$); the self-consistent SCA row is from the old fit
  C0 = c I:

| Entry | $\bar{\boldsymbol\varepsilon}^{\mathsf T}\Delta\bar{\boldsymbol\sigma}$ | $\Delta\bar\sigma_{11}/\bar\sigma_{11}$ (%) |
|---|---|---|
| cFFT, phase parts, degree 3, 2³ / 4³ / 8³ / 16³ partitions | soft at each | −3.84, −3.55, −2.34, −1.76 |
| SCA, $\mathbf C_0=\mathbf L_M$, 64 / 256 / 1024 k-means clusters | soft at each | −2.93, −2.21, −1.71 |
| SCA, self-consistent $\mathbf C_0=c\,\mathbf I$, 64 / 256 / 1024 clusters | stiff at each | +5.18, +3.25, +1.98 |
| Spectral LS on 16³ / 32³ elements | stiff at each | +12.98, +2.35 |

  Every $\mathbf C_0=\mathbf L_M$ entry is soft and monotone, as HS-3 says (the k-means sequence happens to be, with no guarantee); the self-consistent $\mathbf C_0$ lies between the phases, so $W$ has no sign there; the coarse meshes are not restrictions of the 64³ image's space, so no bound applies to them, and their error is the mesh's. cFFT with four matrix clusters per partition gives the same four numbers as with one: in elasticity the matrix carries no polarization, so its clusters are invisible (step 2 of section 4).
- **A cut laminate (lecture, section 10).** A layer whose interfaces cut partitions 6 elements across (`check.py`'s cut laminate refined to 54² elements, 9² partitions) has its worst cluster 24 % off at degree 0, 8.5 % at degree 1, 3.0 % at degree 3, 0.6 % at degree 4, and exact from degree 5. The polarization steps across the cut partitions, which line up along the layer, so their errors add up instead of decaying. Degree 5 follows any profile across 6 elements.
- **The far floor (lecture, section 10).** With Moulinec–Suquet's kernel the floor is ten times higher, a few hundredths: it comes from the element kernel's high-frequency content, which varies from element to element even far from its source and which polynomials smooth over, and Willot's kernel has less of it.
- **Opposite signs (lecture, section 10).** Measured on 100 random glass fibers in PA (contrast 34), biaxial cyclic, 64² partitions of 4 × 4 elements, against Spectral LS on the same mesh, each part alone by refining the others to one cluster per element at full degree, and signed by each step's stiffness. One polarization per inclusion cluster (A2) errs soft at 96–100 % of the steps (0.48 % rms in σ̄11, −1.9 % in every elastic step); one state per matrix cluster (A1) errs stiff at 84–96 % (0.15 %); the far field at degree 3 errs stiff at every step (0.10 %). The parts add up, to 0.06 % rms.
- **GMRES against a direct solve for SCA (lecture, E.4).** On 100 fibers in glass/PA over 25 steps, GMRES and the direct solve take under 0.2 s each at 16 clusters, and GMRES is 8 times faster at 256 clusters and 15 times at 512, with the same answers to the stopping accuracy.
