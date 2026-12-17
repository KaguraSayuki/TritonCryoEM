# Mathematical Implementation of the Active Operators

**English | [中文版 (V023_ACTIVE_OPERATORS_ZH.md)](V023_ACTIVE_OPERATORS_ZH.md) | [Back to English README](../README.md) | [Docs Index](README.md)**

This document describes the mathematical basis, numerical error and measured performance of the eight operators (Op-1…Op-8) in the v0.2.3 single-particle workflow. "Active" means that the operator has a call entry point in the v0.2.3 code and took part in the end-to-end experiments of Section 6; the status of each operator is given in the table of Section 1. The identifiers follow the code documentation. The text is ordered by execution order in the workflow (Op-2 → Op-1 → Op-3 → Op-4 → Op-5 → Op-6 → Op-7 → Op-8). For symbols see the [mathematical notation guide](V023_OPERATOR_NOTATION.md); for internal terms see Section 1.2.

## 1. Processing workflow and code entry points

### 1.1 Workflow overview

The project follows the empirical Bayesian framework of RELION (Scheres, 2012a; 2012b): given a reference volume, the E-step computes the posterior distribution over the pose of each particle, and the M-step updates the reference volume weighted by that posterior. The diagram below shows the stage of each operator and its role in the E-step or M-step.

<p align="center">
  <img src="../figures/v020/fig_v023_active_operators_workflow.png" alt="v0.2.3 single-particle workflow and active operators" width="92%">
</p>

| ID | Stage | Task | Corresponding step in RELION | Code entry point | Status |
|---|---|---|---|---|---|
| [Op-2](#op-2) | Stage 0 | Coarse estimate of the particle center | No direct counterpart; acts like coarse centering before 2D classification | [`cnn_center.py`](../triton_cryoem/cnn_center.py), [`coarse_center.py`](../triton_cryoem/coarse_center.py) (training trials in `legacy/`) | Production (analytic initializer); trained version experimental |
| [Op-1](#op-1) | Stage 0 | Class-average update and centering in 2D classification | M-step and class-center correction of 2D classification | [`class2d.py`](../triton_cryoem/class2d.py) (`PolarClass2DNormal(half_angle=True)`, `stable_class_center_shift`, `transport_class_centers`), [`harmonic_reuse.py`](../triton_cryoem/harmonic_reuse.py) (`reuse_statistics`), [`pose_gauge.py`](../triton_cryoem/pose_gauge.py) (`gauge_center_shift`) | Production |
| [Op-3](#op-3) | Initial model | Exhaustive search over global orientation and translation | Coarse grid search in the E-step of 3D initial model or refinement | [`ab_initio.py`](../triton_cryoem/ab_initio.py) / [`_ab_initio_search.py`](../triton_cryoem/_ab_initio_search.py) (`coarse_search_method="auto"`), [`_pose_cache.py`](../triton_cryoem/_pose_cache.py), [`_pose_wmma.py`](../triton_cryoem/_pose_wmma.py) (`search_bank`), [`_kernels_impl.py`](../triton_cryoem/_kernels_impl.py) / [`_kernels_v2.py`](../triton_cryoem/_kernels_v2.py) | Production |
| [Op-4](#op-4) | Phase 1 | Orientation sampling after translation marginalization | Approximation of the SGD initial-model E-step: sampling instead of summing over all orientations | [`benchmarks/cryoem/jitter4/conditional.py`](../benchmarks/cryoem/jitter4/conditional.py) (`marginal_draw`, `accumulate`) | Experimental (entry point in `benchmarks/`, used in the ablation chain of Section 6.2) |
| [Op-5](#op-5) | Phase 1 | Stochastic gradient estimate for the initial model | Gradient step of the SGD initial model (cf. Punjani et al., 2017) | [`_mstep.py`](../triton_cryoem/_mstep.py) (`ht_gradient`, `_ht_kernel`) | Production |
| [Op-6](#op-6) | Phase 2 | Posterior over global orientation and translation | 3D refinement E-step (global angular search) | [`_polar_row_topk.py`](../triton_cryoem/_polar_row_topk.py), [`_polar_shift_wmma.py`](../triton_cryoem/_polar_shift_wmma.py) (`prepare_shifted_cross`), [`_polar_shift_wmma_v2.py`](../triton_cryoem/_polar_shift_wmma_v2.py), [`polar_ring_fft.py`](../triton_cryoem/polar_ring_fft.py) (`_polar_grid.py` / `_polar_kernels.py` / `_polar_extras.py`), [`polar_symmetry.py`](../triton_cryoem/polar_symmetry.py), [`phase2_peaks.py`](../triton_cryoem/phase2_peaks.py) | Production |
| [Op-7](#op-7) | Phase 3 | Local pose refinement and per-particle defocus refinement | Local search in 3D refinement; per-particle defocus in CtfRefine | [`refinement_v2.py`](../triton_cryoem/refinement_v2.py) / [`_refinement_kernels.py`](../triton_cryoem/_refinement_kernels.py) (`triton_estep_local_cone_rescorable(paired_shifts=True)`, `triton_refine_defocus_1d(method="paired")`) | Production |
| [Op-8](#op-8) | Phase 2/3 | Posterior-weighted back-projection for 3D reconstruction | Back-projection in the 3D refinement M-step (data and weight) | [`_mstep.py`](../triton_cryoem/_mstep.py) (`global_mstep`, `local_mstep`), [`refinement_v2.py`](../triton_cryoem/refinement_v2.py) / [`_refinement_accum.py`](../triton_cryoem/_refinement_accum.py) | Production |

Task names follow RELION terminology such as [initial model generation](https://relion.readthedocs.io/en/release-3.1/SPA_tutorial/InitialModel.html) and [CTF refinement](https://relion.readthedocs.io/en/latest/SPA_tutorial/CtfRefine.html). The equations and implementation details refer to this project and do not describe the RELION implementation. Companion `v0.2.3` production helpers — Rank-5 annular micelle deflation ([`micelle.py`](../triton_cryoem/micelle.py)), per-half solvent masking / 1D Wiener / Chen (2013) postprocessing ([`postprocess.py`](../triton_cryoem/postprocess.py)), and the modular `triton-cryoem-relion` CLI ([`relion/`](../triton_cryoem/relion/cli.py), compatibility facade [`relion_bridge.py`](../triton_cryoem/relion_bridge.py)) — are documented in the [RELION Bridge Guide](RELION_BRIDGE.md) and [Operator Selection Guide](OPERATOR_SELECTION_GUIDE.md).

### 1.2 Glossary

| Term | Meaning |
|---|---|
| Stage 0 | 2D preprocessing before 3D reconstruction, comprising coarse centering (Op-2) and 2D classification (Op-1) |
| Phase 1 / 2 / 3 | In order: stochastic-gradient initial model, global pose refinement, local pose and defocus refinement |
| HT weight | Horvitz–Thompson weight (Horvitz & Thompson, 1952): target probability divided by inclusion probability, used to correct the bias of unequal-probability sampling |
| Gating | Accept/reject rule that decides whether an estimate is adopted; on rejection a default value is used |
| Gauge center | Class averages and particles can be translated together without changing the likelihood; this translational freedom must be fixed by a convention. Called gauge in the code |
| Harmonic reuse | Multiplying cached angular Fourier coefficients by a phase factor instead of recomputing the rotated image (see Op-1) |
| WMMA | Wavefront-level matrix multiply-accumulate instructions on the GPU (AMD rocWMMA). Paths such as `wmma_v2` in this document use them for low-precision matrix products |
| `fused`, `scatter64`, `factorized`, `cached_v2`, `wmma_v2` | Names of different implementations of the same operator, used as comparison baselines in the text |
| $D_2$ fundamental domain | Under $D_2$ point-group symmetry, a fundamental region of the viewing-direction sphere $S^2$, covering about 1/4 of the sphere. Sampling is needed only inside this region |
| Q49 | 49-point translation quadrature grid |
| Soft prior $S_{\rm mean}$ | A 95%/5% mixture of two isotropic Gaussian distributions. The first is centered on the Phase 1 mean translation with a standard deviation of 2 px per axis. The second is centered at zero with a standard deviation of 10 px per axis. The mixture is normalized over valid candidate translations. |
| $e_2$ | Relative L2 error: two-norm of the difference divided by the two-norm of the reference |
| Ordered Top-$k$ agreement | The first $k$ candidates from two implementations have identical indices and identical order |
| Rescoring rate | Fraction of candidates that must be recomputed in single precision after low-precision screening |
| $\mathrm{FSC}_{\mathrm{true},0.143}$ | Resolution at which the independent half-map FSC falls to 0.143 after phase-randomization correction for masking effects (Chen et al., 2013; Rosenthal & Henderson, 2003) |
| Robust FSC, MC95 | The robust estimate in Section 6.2 holds the half-maps and mask fixed and independently randomizes the high-frequency phases of the two half-maps 128 times. For shells 43–58, the mean randomized masked FSC in each shell is used to correct the original masked FSC before finding the 0.143 crossing. MC95 spans the 2.5th and 97.5th percentiles of the resolutions recomputed from 2,500 bootstrap samples of the 128 curves. It measures only Monte Carlo variation from phase randomization. |

### 1.3 Experimental conventions

- Unless stated otherwise, timings were measured with ROCm on a single AMD Radeon RX 9070 XT (16 GB, gfx1201). The platform is Linux or Windows-native ROCm, as given in each record. Warm-up and repetition counts vary by benchmark. In the [operator replay](V023_DERIVATIONS.md#replay), each implementation was warmed up once per setting. The reported medians use 8 timed runs each for the Phase 1 and Phase 2 E-steps and 19 for the Phase 2 M-step.
- Speedup = baseline time ÷ new-implementation time; "further" denotes additional speedup on top of the implementation in the previous row. Speedups from different experiments cannot be multiplied.
- The reference implementation for errors is given in each record, usually an independent CPU FP64 or complex128 implementation.

## 2. Imaging model and weighted residual

**Start with one particle image.** Given a 3D reference volume $V$, take the Fourier central slice at orientation $R$, multiply it by the CTF of the image and change its phase according to translation $s$; this gives the predicted image. After the observation is shifted back to the origin, the weighted squared difference between prediction and observation is

$$
D_n(R,s)=\sum_{k\in\mathcal K} w_{nk}\left|C_{nk}(\mathcal P_R V) _ k-Y_{nk}e^{i\phi_k(s)}\right|^2,\qquad
\phi_k(s)=2\pi(k_xs_x+k_ys_y)/D_0,
$$

where $n$ is the particle index, $k=(k_x,k_y)$ is a 2D frequency (in cycles per box), and $\mathcal K$ is the full 2D frequency grid inside the band (conjugate points included). $Y_{nk}$ is the observed spectrum, $C_{nk}$ the signed real-valued contrast transfer function (CTF), and $w_{nk}$ the inverse noise variance (noise precision). $\mathcal P_R V$ denotes the central slice extracted from the 3D Fourier volume $V$ at orientation $R$. $s=(s_x,s_y)$ and the box size $D_0$ are both in original-image pixels, $\phi_k(s)$ is the correction phase (rad), and $i^2=-1$.

**Half spectrum and multiplicity.** The spectrum of a real image satisfies Hermitian symmetry $Y_{n,-k}=\overline{Y_{nk}}$, so the implementation stores only the half spectrum (real-FFT layout, $k_x\ge0$). When summing over the half spectrum, each frequency is multiplied by a multiplicity $\nu_k$: 1 for the $k_x=0$ column (which already contains its conjugate pairs) and 2 for all other columns. For even boxes the Nyquist column $k_x=D/2$ should take 1; the band radii of all operators in this document are smaller than $D/2$, so the Nyquist column lies outside the band and does not affect the results. Below, $w_{nk}$ never includes the multiplicity; wherever a sum runs over the half spectrum, $\nu_k$ or the factor 2 is written explicitly. In the implementations of Op-5 and Op-8 the noise precision depends only on frequency and is written $w_k$ (i.e. $w_{nk}=w_k$).

Coordinates and shifts must use the same pixel scale. Under a Gaussian noise model, $-\tfrac12 D_n$ equals the log-likelihood up to a constant: the smaller the residual, the larger the likelihood. A coarse search can take the minimum directly; a posterior estimate must also include the prior and weight several plausible poses by probability.

**Which term changes under translation?** Expanding the complex squared difference at one frequency and using the unit modulus of the phase factor gives

$$
\lvert F-Ye^{i\phi}\rvert^2
=(F-Ye^{i\phi})(\bar F-\bar Y e^{-i\phi})
=\lvert F\rvert^2+\lvert Y\rvert^2-2\Re(\bar F Y e^{i\phi}),
$$

where $F=C_{nk}(\mathcal P_R V) _ k$ is the prediction, $Y=Y_{nk}$, $\phi=\phi_k(s)$, the bar denotes complex conjugation and $\Re$ takes the real part. At fixed orientation, comparing translations requires updating only the last, correlation term. When the orientation changes, the template energy $\lvert F\rvert^2$ generally changes as well and cannot be dropped.

## 3. Ideas borrowed from tensor index analysis

**Which quantities must be computed together?** Section 1 of the preprint *Arithmetic tensor geometry* ([OpenAI, 2026](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/build/main.tex)) calls an index shared by several factors a shared index. Taking frequency $k$ as an example, the observation and the CTF must be multiplied at the same $k$; summing over $k$ afterwards removes this index from the result, a step called contraction. The other concept used is the **support**, i.e. the set of positions that can receive a nonzero contribution.

These concepts are used for only two operators:

- **Op-2 (particle centering)**: whether quantities at the same frequency can be combined before the translation is introduced, which determines the order of the multiplications. Derivation: [particle-centering derivation](V023_DERIVATIONS.md#centering).
- **Op-5 (stochastic gradient)**: which 3D voxels can receive contributions for a given band, which determines the size of the accumulation buffer. Derivation: [gradient derivation](V023_DERIVATIONS.md#gradient).

The preprint measures the cost of shared indices by a geometric distance on an auxiliary plane. The two operators above borrow only the analysis of index dependencies and supports; they do not compute this geometric cost, nor do they use the preprint's lower bounds to predict running time. The remaining operators (Op-1, Op-3, Op-4, Op-6, Op-7, Op-8) also reuse intermediate results; for example, [Op-3 and Op-6](V023_DERIVATIONS.md#search) reuse slices and row-wise score summaries, and [Op-8](V023_DERIVATIONS.md#backprojection) first combines the translations of one orientation. Such reuse is ordinary algebraic reordering, however, and should not be attributed to the preprint. Below, each operator is compared with the classical direct algorithm for its task, and two kinds of change are distinguished: those that change only the order of computation, and those that change the statistical model.

## 4. Stage 0: 2D preprocessing

<a id="op-2"></a>

### Op-2　Coarse estimate of the particle center

- **Input**: particle spectra $Y_{nk}$, CTF $C_{nk}$, noise precision $w_{nk}$, radial reference $T_k$.
- **Output**: per-particle translation score map $z_n(s)$ and the gated center of the fine search grid.
- **Assumptions**: the projection is approximately circularly symmetric, with second-order (elliptical) deformation allowed; the deformation coefficients have a standard normal prior.

**How does this differ from the classical algorithm?** Cross-correlation with a single circular template takes the position of the correlation peak as the translation estimate. Here the projection may be slightly elliptical and the deformation coefficients are integrated out, so the peak position can differ from that of the circular template. Computationally, three inverse FFTs give the correlation values for all translations under the same model at once, without summing translation by translation.

**Where should the translation grid of the fine search be placed?** The particle center is first estimated with an approximately circularly symmetric reference. To allow slightly elliptical projections, two components $\cos 2\theta_k$ and $\sin 2\theta_k$ are added; their coefficients jointly determine the amount and direction of elongation. Assuming the two coefficients are independent and standard normal, all shapes can be integrated out to obtain the marginal likelihood.

Let $T_k$ be the radial reference, and $g_0$, $g_2$ be interpolated from five radial nodes each. The circularly symmetric template and the two shape components at each frequency are

$$
T_{0k}=g_0(k)T_k,\qquad t_k=0.2\,g_2(k)T_k(\cos 2\theta_k,\sin 2\theta_k)^\top,
$$

where $\theta_k$ is the azimuth of the frequency (rad), $g_0$ and $g_2$ set the radial amplitude of the circular template and of the second-order shape components respectively, $t_k$ is the two-component column vector, and $0.2$ is the amplitude factor used in the implementation.

Each translation requires three correlation values. $h_{n,0}$ measures the agreement between the circular template and the image; the other two, after subtracting the contribution of the circular template, form the vector $v_n$. The analytic model gives the log score

$$
z_n(s)=h_{n,0}(s)+\tfrac12 v_n(s)^\top G_n^{-1}v_n(s),
$$

where $z_n(s)$ is the log marginal likelihood after integrating out the shape coefficients, with translation-independent constants omitted; $G_n$ is defined below.

**How does a shared frequency reduce computation?** For the circular template, computing the correlation at one translation directly requires multiplying each frequency by the corresponding translation phase and summing. Keeping the translation-independent product in the frequency domain gives

$$
h_{n,0}(s)=\sum_{k\in\mathcal K}Y_{nk}C_{nk}w_{nk}T_{0k}e^{i\phi_k(s)}
=\mathcal F_{\mathrm{sum}}^{-1}\!\left\lbrack(Y_{nk}C_{nk}w_{nk})T_{0k}\right\rbrack(s),
$$

where $\mathcal F_{\mathrm{sum}}^{-1}$ denotes the inverse discrete Fourier transform without division by the number of grid points, coefficients outside the band are set to zero, and $s$ takes the corresponding periodic grid points. Replacing $T_{0k}$ by either component of $t_k$ gives the other two correlation maps. All three share the same $Y_{nk}C_{nk}w_{nk}$. [`_maps` in the code](../triton_cryoem/cnn_center.py) stores only the half spectrum and lets the inverse real FFT supply the conjugate terms, so the phase combinations of every translation with every frequency need not be stored.

The half-spectrum multiplicity must be included explicitly when computing template energies. Let $W_{nk}=\nu_k w_{nk}C_{nk}^2$, with $\nu_k=1+\mathbf 1_{k_x\ne0}$ in the implementation (see Section 2). Then

$$
G_n=I_2+\sum_k W_{nk}t_kt_k^\top,\qquad v_n(s)=h_{n,1:2}(s)-\sum_k W_{nk}T_{0k}t_k,
$$

where $I_2$ is the 2×2 identity, $h_{n,1:2}$ are the correlations of the cosine and sine channels in that order, and the indicator $\mathbf1_{k_x\ne0}$ is 1 when the horizontal frequency is nonzero and 0 otherwise. $G_n$ is the weighted Gram matrix of the two shape components plus the identity; the identity comes from the standard normal prior. Astigmatism correlates the two components, so the off-diagonal entries are kept. $G_n$ does not depend on the translation and is computed and inverted once per image. At initialization, the readout adds the circular-template correlation to half the quadratic shape term. The training code in `legacy/` can learn the weights of a $3\times3$ convolution over these two channels with periodic boundary conditions.

**Why not try elliptical shapes one by one?** Write the template with a 2D coefficient $a$ as $T_{0k}+t_k^\top a$. Expanding the weighted residual, the cross terms between the circular template and the two shape components give exactly the subtracted term in $v_n$, and the standard normal prior contributes $-a^\top a/2$. Omitting constants independent of both shape and translation, the log joint density can be completed to a square:

$$
\begin{aligned}
h_{n,0}(s)+a^\top v-\tfrac12 a^\top G a
&=h_{n,0}(s)+\tfrac12 v^\top G^{-1}v\\
&\quad-\tfrac12(a-G^{-1}v)^\top G(a-G^{-1}v),
\end{aligned}
$$

where $v=v_n(s)$ and $G=G_n$. Exponentiating the right side and integrating over $a$ amounts to a 2D Gaussian integral centered at $G^{-1}v$, whose value $2\pi/\sqrt{\det G}$ does not depend on the center. Since $G$ of a given particle does not change with translation, this factor cancels when translations are compared; taking the logarithm gives $z_n(s)$.

**When is the estimate adopted?** After adding a zero-centered Gaussian prior to $z_n(s)$, the posterior mean near the peak is taken as the center estimate. Adoption requires four conditions to hold simultaneously: the raw score map has sufficient variation; the posterior probability of the peak neighborhood is at least 0.5; the posterior width does not exceed an upper limit; and the posterior probability on the boundary of the search window is below 0.05. If any condition fails, the fine grid remains centered at zero. Periodic translation equivariance of the score map holds for the full score map before the prior is added.

- **Experimental results**
  - The 80S blind test uses the analytic model by default. The model has 16 parameters. Each of $g_0$ and $g_2$ has five radial gains. Each of the two readout channels has three weights, one for the center, one shared by the four axial neighbors and one shared by the four diagonal neighbors. All gains start at 1 and both weight triples at $(1,0,0)$. The analytic model requires no training.
  - Data: 1,639 held-out particles from `EMPIAR-10335`; platform: CPU. Full-batch inference takes `0.267 s`. The analytic model accepts 33.62% of particles, with a median localization error of `3.20 px` on the accepted subset. Measured as the fraction of particles whose fine grid covers the true center, the zero-anchor baseline is 10.43% and the analytic model 26.85%.
  - After 8 epochs of weakly supervised training, the validation loss decreases by `0.771 nats` and the gross error rate falls from 4.72% to 2.00%; the gating acceptance rate, however, drops to 9.15%.

---

<a id="op-1"></a>

### Op-1　Class-average update and centering in 2D classification

- **Input**: polar samples of aligned particles, posterior weights over class and pose, CTF, noise precision.
- **Output**: the class-average spectrum $x$ of each class and the class-center shift $\delta_c$.
- **Assumptions**: particles within a class are aligned according to the current poses; the regularization operator $\Lambda$ is Hermitian positive semidefinite.

**How does this differ from the classical algorithm?** If aligned particles share one Cartesian grid and the regularization is independent per frequency, the class average at each frequency can be written as $b/(W+\Lambda_{kk})$, where $\Lambda_{kk}$ is the regularization weight of that frequency. The M-step of RELION 2D classification uses this per-frequency form. In this implementation, a polar sample is interpolated from several neighboring grid points, so per-point division would miss the coupling between grid points and a joint solve is needed. Half-turn merging only removes repeated work and does not change the solution.

**How is a 2D class average estimated from aligned particles?** At each sample point, the observation is multiplied by the CTF and the noise precision and accumulated with class and pose weights, giving the data term $b$; accumulating the squared CTF with the same weights gives the information $W$. Frequencies where the CTF is near zero contribute little. Because polar interpolation couples the frequencies, the code solves, on the retained nonzero band, with preconditioned conjugate gradients (PCG)

$$
(\mathcal A^{\ast}\,\mathrm{diag}(W)\mathcal A+\Lambda)x=\mathcal A^{\ast}b,
$$

where $x$ is the unknown class-average spectrum, $\Lambda$ the regularization operator, and $\mathrm{diag}(W)$ pointwise multiplication by the weight $W$. $\mathcal A$ samples the class-average spectrum onto polar rings and limits the angular band; $\mathcal A^{\ast}$ sends data back to the original grid with the same interpolation weights. Here $b$ and $W$ already include the radial quadrature weights. The spectra of a real image in opposite directions are complex conjugates, so the half-turn mode can combine the two halves of the data into $b_0+\bar b_1$ and the weights into $W_0+W_1$. This still keeps the astigmatic differences of each direction.

**Why can particles be combined first?** At one polar sample point, expand the squared difference of each aligned observation and sum over the samples of the class:

$$
\sum_p a_p\lvert C_p u-y_p\rvert^2
=\underbrace{\sum_p a_p C_p^2} _ {W}\lvert u\rvert^2
-2\Re\!\left(\bar u\underbrace{\sum_p a_p C_p y_p} _ {b}\right)
+\sum_p a_p\lvert y_p\rvert^2,
$$

where $p$ runs over particles and their candidate poses, $a_p$ is the product of posterior probability, noise precision and quadrature weight, $C_p$ and $y_p$ are the CTF and aligned observation at this sample point, and $u$ is the value of $\mathcal A x$ at this point. The last term does not depend on $x$. Summing over all sample points, adding the regularization term $x^{\ast}\Lambda x$ and setting the partial derivatives with respect to the real and imaginary parts to zero gives the normal equation above. Each iteration therefore needs only $W$, $b$ and the regularization operator, without re-reading the particles.

**Why is a half turn sufficient?** Let $E$ complete half-turn samples $u$ to $[u,\bar u]$, and let $P$ be the angular band-limiting projection. When the projection kernel is real and even, projecting the full turn equals projecting on the half turn (denoted $P_h$) and then completing, i.e. $PE=EP_h$. Taking adjoints with respect to the real inner product gives

$$
E^{\ast} P\,\mathrm{diag}(W)\,P E u = P_h\big\lbrack(W_0 + W_1) P_h u\big\rbrack, \qquad E^{\ast} P b = P_h(b_0 + \bar{b}_1),
$$

where subscripts $0$ and $1$ denote the first and second half turns, and $E^{\ast}$ conjugates the second half and adds it to the first.

Derivation: taking the adjoint of $PE=EP_h$ gives $E^{\ast}P=P_hE^{\ast}$. With $E^{\ast}\lbrack a,b\rbrack=a+\bar b$ (for any two half-turn segments $a$, $b$), $E^{\ast}\mathrm{diag}(W)Eu=W_0u+\overline{W_1\bar u}=(W_0+W_1)u$. The last step requires only real weights; the two halves may have different weights.

**Why can search results be reused?** Rotating an image shifts the angular coordinate of every ring, so the $h$-th angular Fourier coefficient is simply multiplied by $e^{-ih\alpha}$. Reuse requires three conditions: both computations use the same polar grid; $0<4L<A$; and the observation cache contains no radial window used only for the search. The cross and energy terms are inverse-transformed separately, and the radial weights that the solver will apply again are divided out.

The reason for $4L<A$: the cross term has maximum order $L$, while the energy term, a squared modulus, has maximum order $2L$; for energy coefficients of order $2L$ not to alias on $A$ samples per turn, the sampling theorem requires $A>2\cdot2L=4L$.

The expression below sums the samples belonging to class $c$ with their weights. The cache stores the real signal of even orders and the imaginary signal of odd orders separately, and $\sigma_h$ restores the complex representation.

$$
\begin{aligned}\hat b_{c,r,h}&=\sum_{p\in c} w_p\sigma_h e^{-ih\alpha_p}\hat Y_{p,r,h},\\ \hat e_{c,r,2h}&=\sum_{p\in c} w_p e^{-2ih\alpha_p}\hat E_{p,r,2h},\\ \sigma_h&=\begin{cases}1&h\text{ even}\\i&h\text{ odd}\end{cases}\end{aligned}
$$

where $p$ is a pose sample assigned to class $c$, $w_p$ its class-and-pose weight (not to be confused with the noise precision $w_{nk}$), $\alpha_p$ the in-plane angle (rad), $r$ the ring index and $h$ the harmonic order. $\hat Y$ and $\hat E$ are the cached cross and energy coefficients, and $\hat b$ and $\hat e$ the rotated, class-accumulated results. $L$ is the highest retained order and $A$ the number of samples per full turn.

On one ring let $\theta$ be the azimuth. Rotating the harmonic $e^{ih\theta}$ by $\alpha$ gives $e^{ih(\theta-\alpha)}=e^{-ih\alpha}e^{ih\theta}$, so rotation changes only the phase of the coefficient. The energy is equal at $\theta$ and $\theta+\pi$, and the contributions of these two points to the order-$h$ coefficient carry the common factor $1+(-1)^h$; odd orders therefore cancel exactly, and only even orders of the energy need to be stored.

**How is drift of the class center prevented?** The implementation provides two methods.

1. Correct inversely using the centroid of the positive-contrast part; try $\pm1$ pixel along each axis and estimate an upper bound $\gamma_{\rm fb}$ on the feedback gain by finite differences; if $\gamma_{\rm fb}\ge1$, reject the move.
2. Keeping the classification probabilities fixed, estimate the curvature $H_g=I_2-\bar\Sigma_{\rm within}/\sigma^2$ from the within-particle translation posterior covariance, solve $H_g d=\bar s$ and clip the step. The particles are split alternately into two groups, each of which must have sufficient weight, positive curvature and a positive predicted prior gain. Both groups share the same template, so this check cannot replace an independent half-map test.

Here $\bar s$ is the weighted mean translation in the class frame (px), $\bar\Sigma_{\rm within}$ the weighted mean within-particle translation covariance (px²), $\sigma$ the standard deviation of the translation prior (px), and $d$ the shift before clipping (px).

For the second method, by default particles with more than 5% of their posterior mass on the boundary of the translation window are excluded, and each half group must have an effective mass of at least 16. A move is considered only if the raw step exceeds 0.5 px, and a single move is at most 1 px. If the class average has moved by $\delta_c$, the next round rotates this shift back into each particle's frame and corrects the search center with the sampling weights:

$$
s'=s-\sum_p w_p R_{\alpha_p}^{\top}\delta_{c_p},
$$

where $s$ and $s'$ are the search centers of the same particle before and after the update (px), $c_p$ is the class of the sample, $R_{\alpha_p}^{\top}$ rotates the class shift $\delta_{c_p}$ from the class frame back into the particle frame, and $w_p$ is normalized.

Derivation: for a fixed pose, keeping the relative position of particle and template unchanged requires $R_{\alpha_p}s'+\delta_{c_p}=R_{\alpha_p}s$. Left-multiplying by the inverse rotation $R_{\alpha_p}^{\top}$ and averaging over the candidates with normalized weights gives the minus sign and weighted sum above.

- **Error analysis**
  - The reference is an independent CPU FP64 full-turn interpolation and its adjoint. In the FP64 case, the maximum absolute errors of the forward operator, the scattered input of the normal operator and the right-hand side are $1.07\times10^{-14}$, $5.33\times10^{-15}$ and $3.33\times10^{-16}$ respectively.
  - On a real `EMPIAR-10335` 32-particle batch (18–50 rings, FP32, backward nodes accumulated in FP64), the $e_2$ of the normal-operator application decreases from $3.71\text{–}4.00\times10^{-7}$ for the old full-turn implementation to $3.02\text{–}3.36\times10^{-7}$.
  - Unit test: two peaks shifted by 1 px in the same direction. The old local-window operator amplified the bias to `1.389 px` (feedback gain 1.397 for archived class 14); `stable_class_center_shift` has gain 0.003 and returns the shift to zero. The maximum centroid difference between the matrix-form 15-moment computation and explicit reduction is $2.9\times10^{-6}$ px.
- **Experimental results**
  - Single application of the normal operator: against the old full-turn implementation, 1.28×–1.37× faster for 18–50 rings (50 rings `10.19 → 7.46 ms`; table construction amortized over 3–4 PCG calls).
  - 15 moments: GEMM instead of explicit reduction, `1.719 → 0.701 ms` (2.45×).
  - `EMPIAR-10335` K=24 diagnostic (11,402 particles): the reliable-particle fraction rises from 66.51% to 71.34%, an increase of 4.83 percentage points. A different metric, "net hits gained", is +1,183 particles, i.e. 10.38% of all particles. Once stability checks begin, a particle is “reliable” if it meets four conditions in two consecutive rounds. Its translation posterior width is at most 4 px, at least 0.5 of the probability lies within 4 px of the mean, less than 0.05 lies on the search boundary, and the mean moves by less than 2 px from the preceding round. A “hit” means the posterior mean lies within 4 px of the withheld reference translation in Euclidean distance. There were 3,030 gains and 1,847 losses, for a net gain of 1,183.
  - Harmonic reuse reduces the integrated Stage 0 compute time from `594.3 s` to `555.2 s`.

## 5. 3D reconstruction: initial model, global refinement and local refinement

<a id="op-3"></a>

### Op-3　Global orientation and translation search for the initial model

- **Input**: particle spectra, CTF, a bank of reference-volume slices ($M$ orientations), $Q$ candidate translations.
- **Output**: for each particle, the top $N_{\rm top}$ orientations ranked by "residual at the best translation of each orientation".
- **Assumptions**: the equation below describes Cartesian coarse search without additional frequency weighting. On the independent half-spectrum, DC has weight 0 and each other frequency has weight 2 to include its conjugate. The code does not require pre-whitened inputs.

**How does this differ from the classical algorithm?** Exhaustive per-pose search generates a predicted image and computes a residual for every combination of orientation and translation. Here the residual is split into two energy terms and one correlation term, and the slice of an orientation is reused for all translations. On the same grid and in exact arithmetic, the ranking by the best translation of each orientation is identical to direct exhaustive search. Low-precision screening additionally requires reliable error bounds; see below.

**Which quantities can be shared?** Suppose one particle is compared against 100 orientations with 9 translations each. With defocus fixed, the CTF at a given frequency is the same in all 900 comparisons; the 3D slice varies with orientation, but the same slice serves all 9 translations. It therefore suffices to compute the CTF once, extract 100 slices and then compare phases one by one; all 900 candidates still take part in the comparison.

**Which candidates does the coarse search keep?** The DC term is removed on the independent half spectrum. The independent half spectrum keeps one of each conjugate pair (in the $k_x=0$ column only $k_y>0$), so counting each nonzero frequency twice is exact. For each orientation all translations are scanned first, and then the top $N_{\rm top}$ orientations are selected by their minimum residuals. For example, an orientation with two almost equally good translations still occupies only one slot.

$$
D_{njq}=2\sum_{k\ne0}\left|C_{nk}P_{jk}-Y_{nk}e^{i\phi_k(s_{nq})}\right|^2,\qquad D_{nj}^{\min}=\min_q D_{njq},
$$

where $P_{jk}$ is the slice value of orientation $j$, $s_{nq}$ the $q$-th candidate translation (px), $D_{njq}$ the residual sum of squares of this combination, and $D_{nj}^{\min}$ the minimum residual at fixed orientation. The factor 2 accounts for conjugate frequencies.

**How is pointwise differencing turned into an inner product?** Sum the identity of Section 2 over the nonzero frequencies of the independent half spectrum, keeping the factor 2:

$$
\begin{aligned}
D_{njq}&=E_n+2\sum_{k\ne0} C_{nk}^2\lvert P_{jk}\rvert^2
-4\Re\sum_{k\ne0}\bar P_{jk}\tilde Y_{nqk},\\
E_n&=2\sum_{k\ne0}\lvert Y_{nk}\rvert^2,\qquad
\tilde Y_{nqk}=C_{nk}Y_{nk}e^{i\phi_k(s_{nq})},
\end{aligned}
$$

where $E_n$ is the observation energy, computed once per particle, and $\tilde Y_{nqk}$ is the CTF-multiplied, phase-shifted observation shared by all orientations. The second term does not depend on translation. At fixed orientation the minimum residual corresponds to the largest real correlation, so only the last inner product needs to be computed per translation; adding back the first two terms recovers the residual.

`cached_v2` reuses projections, and translations can be processed in any order. The optional `wmma_v2` first estimates lower and upper bounds of the residual with low-precision matrix products: if a candidate's lower bound is already worse than the upper bounds of the $N_{\rm top}$ orientations retained in the block, it is skipped; the remaining candidates are rescored in single precision. When conditions such as a complete frequency disk, device or workspace are not met, the dispatcher falls back to exhaustive search.

For example, suppose a block must retain two orientations and the upper bounds of the residuals at the best translation of three orientations are 5, 7 and 11. The first two orientations are guaranteed to reach a residual of 7 or less, so candidates with lower bound greater than 7 can be skipped, while those with lower bound equal to 7 must still be rescored. In general, let $D_{njq}^{\rm lo}$ and $D_{njq}^{\rm hi}$ be the lower and upper bounds of the residual and $\tau$ the $N_{\rm top}$-th smallest of the values $\min_q D_{njq}^{\rm hi}$ over orientations; the rescoring condition is $D_{njq}^{\rm lo}\le\tau$. As long as the bounds truly enclose the exact values, this pruning never loses a true top-$N_{\rm top}$ orientation.

- **Error analysis**
  - Construction of the `wmma_v2` error bounds: $E_n$ is kept in FP32; inner products are row-scaled, rounded to FP16 and accumulated in FP32; the rounding error is bounded by the Cauchy–Schwarz inequality, and the safety margin is widened accordingly.
  - Data: real `EMPIAR-10335` 32-particle batches with 294,912 and 819,200 candidates. The reference is an independent Torch FP64 implementation. Both implementations give 128/128 ordered Top-4 agreement, with a maximum relative residual difference of $1.316\times10^{-7}$ and a WMMA rescoring rate of 0.67%–2.35%.
- **Experimental results** (baseline: exhaustive per-pose search)
  - Synthetic single batch ($M=1024$): 4.97×–6.49× faster; 8.24× with the fixed-volume cache added.
  - Real `EMPIAR-10335` batches: `cached_v2` 3.89×–5.86× faster. At $r=54$, $Q=25$, `chunk=1024`, `wmma_v2` takes `6.85 ms` (4.57×), a further 1.18× over the cached path at the same chunk size.
  - Single-GPU multi-translation searches that meet the conditions use the cached path by default.

---

<a id="op-4"></a>

### Op-4　Orientation sampling after translation marginalization

- **Input**: joint log-weights $s_{nqva}$ of all orientations and translations for each particle.
- **Output**: 15 selected orientations per particle, their HT-corrected weights $h_{nt}$, and the conditional translation distribution of each selected orientation.
- **Assumptions**: the orientation space is discrete; sampling is without replacement with a fixed sample size of 15.

**How does this differ from the classical algorithm?** Op-3 ranks each orientation by its best translation. Here, as in the E-step of classical EM, all translations are summed, but only a subset of orientations is drawn and passed to the gradient computation of Op-5. Compared with the full posterior sum, sampling introduces random error; the inclusion-probability correction keeps the expectation of the weighted sum unchanged (see the unbiasedness derivation below).

**How are orientations compared when a particle has several plausible translations?** Add up the probabilities of all translations under the same orientation. Suppose orientation A has two translation weights 0.3 and 0.3, and orientation B has 0.4 and 0: although B has a higher single peak, A has the larger total weight. The code computes in the log domain

$$
z_{nva}=\log\sum_q e^{s_{nqva}},\qquad p(q\mid n,v,a)=e^{s_{nqva}-z_{nva}},
$$

where $s_{nqva}$ is the joint log-weight of translation $q$, viewing direction $v$ and in-plane angle $a$, $z_{nva}$ is the orientation log-weight after marginalizing translation, and $p(q\mid n,v,a)$ is the conditional translation probability given the orientation, summing to 1 over $q$.

For fixed $n,v,a$, the joint weight factorizes into the total orientation weight times the conditional translation probability: $e^{s_{nqva}}=e^{z_{nva}}p(q\mid n,v,a)$. Summing over $q$ leaves only $e^{z_{nva}}$ on the right. Sampling therefore needs only the total weight of each orientation; once an orientation is selected, dividing the joint weights by the total weight recovers the conditional probabilities of its translations.

An orientation $t=(v,a)$ consists of a viewing direction and an in-plane angle. Adding independent standard Gumbel noise to the log-weight of each orientation, sorting and taking the top entries is equivalent to sampling without replacement according to the weights (Gumbel-top-$k$; Kool et al., 2019). Each block first keeps 16 candidates; after merging across blocks the final 15 orientations are determined, and the 16th is used to compute inclusion probabilities. The full conditional translation distribution is kept for each selected orientation.

For example, on the 49-point translation grid (Q49), if orientation A above is drawn, each of its two nonzero translations has conditional probability 0.5, and the subsequent gradient estimate uses both positions. The implementation processes 128 viewing directions at a time and recomputes translation scores only for orientations selected within the block.

The log-weights are first normalized to orientation probabilities $\pi_{nt}$. Let $\kappa_n$ be the 16th-ranked global value of $\log\pi_{nt}+g_{nt}$. For a selected orientation, the corrected weight is

$$
h_{nt}=\frac{\pi_{nt}}{1-\exp[-\exp(\log\pi_{nt}-\kappa_n)]},
$$

where $\pi_{nt}$ is the probability normalized over all orientations and $g_{nt}$ an independent standard Gumbel perturbation. For a selected $t$, $\kappa_n$ equals the 15th-ranked perturbed score among the other candidates, i.e. the threshold that $t$ must exceed to be selected. With the perturbed scores of the other candidates fixed, the denominator is the conditional probability that $t$ exceeds this threshold. This construction is the same as priority sampling (Duffield et al., 2007) and the without-replacement estimator of Kool et al. (2019).

Derivation of the denominator: the distribution function of a standard Gumbel variable is $\Pr(g\le x)=\exp(-e^{-x})$. Setting $x=\kappa_n-\log\pi_{nt}$ and taking the complementary probability gives the denominator above.

Unbiasedness: let $p_{\rm in}$ be the inclusion probability with the other candidates fixed; the expected weight contributed by this orientation is $p_{\rm in}(\pi_{nt}/p_{\rm in})+(1-p_{\rm in})\cdot0=\pi_{nt}$. Taking the expectation over the other candidates does not change this. This is why Op-5 divides by the inclusion probability. Note that $h_{nt}$ is no longer forced to sum to 1, since doing so would in general introduce bias.

- **Error analysis**
  - With fixed quantized inputs, compared with the original implementation: 9,600/9,600 ordered sampled orientations across 5 sizes agree exactly; against an FP64 reference on the raw observations, the error of the translation-marginalized LSE is $4.757\times10^{-4}$ (original implementation $4.756\times10^{-4}$).
  - Ablation of intermediate coefficient precision:
    - FP32 (default): changing only to a translation-contiguous layout gives 1.36×, with results identical element by element to the original implementation.
    - FP16 (power-of-two scaling at both ends): 1.41×, still 9,600/9,600 agreement; kept as the option `--fp16-coefficients`.
    - BF16: with only 7 mantissa bits, ordered agreement falls to 7,319/9,600 and the marginal LSE error grows 6.8-fold ($3.231\times10^{-3}$); therefore removed.
- **Experimental results**
  - Scheduling: the first particle-major version was slower (0.521×); after switching to viewing-direction-major scheduling, the 5 sizes ($V=512\ldots4096$) together run 1.910× faster per batch (`1,363.71 → 713.91 ms`).
  - Switching to the translation-contiguous FP32 layout gives a further 1.36× (`738.28 → 542.04 ms`).
  - End to end: Phase 1 on `EMPIAR-10335` with 4 px perturbations decreases from `330.9 s` to `181.2 s`; with the automatic $D_2$ fundamental domain added it is `108.5 s`, and peak memory `2.81 → 1.96 GiB` (see Section 6.2).

---

<a id="op-5"></a>

### Op-5　Stochastic gradient estimate for the initial model

- **Input**: the selected orientations, HT weights $h_{nt}$ and conditional translation distributions from Op-4; the current reference volume; CTF and noise precision $w_k$.
- **Output**: the gradient on the 3D frequency grid, the diagonal approximation of the normal equation (denominator), the residual power $P^{\rm raw}_k$, and the fit score $S_t$ of each sample.
- **Assumptions**: orientation samples come from Op-4; trilinear interpolation; the band lies entirely inside the 3D grid.

**How does this differ from the classical algorithm?** The full posterior gradient weights every orientation and every translation term by term. Here orientations are first drawn by [Op-4](#op-4), and the conditional mean over all translations of the selected orientations is then taken. The random error comes only from orientation sampling. For a given batch of samples, reusing the CTF and narrowing the accumulation range change neither the gradient nor the weights.

**Which quantities do not depend on the sampled orientation?** In [`ht_gradient`](../triton_cryoem/_mstep.py), if one row corresponds to one particle with 15 orientations in the row, a frequency needs only one $C_{nk}$ but 15 different slice values. With precomputation enabled, 32 particles with 221 frequencies each require only $32\times221=7\,072$ CTF values; recomputing per orientation would require $7\,072\times15=106\,080$. [The conditional-translation branch of Op-4](../benchmarks/cryoem/jitter4/conditional.py) expands each selected orientation into its own row, with one orientation per row, so this 15-fold difference does not apply to that branch.

**Why does low frequency need only a small block of the 3D grid?** An ideal rotation preserves vector length, so a point on the slice keeps its distance from the origin when rotated into 3D. Hence

$$
\big\lvert [R(k_x,k_y,0)^\top]_j\big\rvert
\le \lVert R(k_x,k_y,0)^\top\rVert_2
=\sqrt{k_x^2+k_y^2}\le r ,
$$

where $j$ is any component of the 3D coordinate, $R$ an orthogonal rotation matrix, and $r$ the radius of the retained frequency disk (in frequency grid units). Even with trilinear interpolation, contributions reach only neighboring grid points. The code estimates the range from the row norms of the actual rotation matrices and leaves margins for interpolation and rounding. If $r=12$ and the computed bound is 14, each partition of the half spectrum needs only $15\times29\times29=12\,615$ grid points; if the range is too large, the full grid is used. This support restriction discards no sample inside the band.

**With only 15 orientations drawn, how is the contribution of all orientations estimated?** An orientation with low inclusion probability, once drawn, must have its contribution scaled up accordingly. The HT weight $h_{nt}$ (Op-4) is exactly the target probability divided by the inclusion probability.

For sample $t$, let $U_{tk}$ be the observation shifted back to the origin, $F_{tk}$ the CTF-multiplied prediction, and $r_{tk}=F_{tk}-U_{tk}$ the complex residual. The contributions of each frequency to the gradient and to the row sum of the normal equation are

$$
m_t w_k C_{nk}r_{tk},\qquad m_t w_k C_{nk}^2,\qquad m_t=h_{nt}/N,
$$

where $N$ is the number of original particles in the batch (normalization uses the original particle count even after orientations are expanded), $h_{nt}$ is the HT weight from Op-4, and $w_k$ the noise precision of the frequency. The first term keeps the complex phase of the residual; the second measures how strongly the frequency constrains the reconstruction.

**Why is the CTF applied once in the gradient but twice in the weight?** Let $u$ be the complex amplitude of the slice at this point. Differentiating with respect to the real and imaginary parts and combining into a complex number gives

$$
\nabla_u \tfrac12 m_t w_k\lvert C_{nk}u-U_{tk}\rvert^2
=m_t w_k C_{nk}(C_{nk}u-U_{tk}),
$$

where $\nabla_u$ denotes the gradient formed by the two real partial derivatives, and $F_{tk}=C_{nk}u$. Differentiating once more, the curvature of both real and imaginary parts is $m_t w_k C_{nk}^2$. Let the eight interpolation coefficients be $\beta_i$; since $\sum_j\beta_j=1$, the sum of the interpolation factors in row $i$ is $\sum_j\beta_i\beta_j=\beta_i$. The row sum therefore distributes the curvature by $\beta_i$, and only the diagonal entries use $\beta_i^2$.

Both terms are distributed to the eight neighboring voxels with trilinear interpolation weights. The weight of each corner is the product of three axial weights, which is what "rank one" means here. All voxels that can receive contributions form the support of the computation. Low-frequency samples affect only the neighborhood of the origin, so a smaller buffer can be accumulated in batches.

For example, if a sample point lies 0.2, 0.3 and 0.5 grid units from the lower corner of its cell along the three axes, the weight of that corner is $0.8\times0.7\times0.5=0.28$, and the weights of the eight corners sum to 1. If the frequency has to be folded back into the stored half spectrum, the complex residual is conjugated and the real weight is unchanged.

$$
P_k^{\rm raw}=\sum_t m_t\lvert r_{tk}\rvert^2,\qquad S_t=\sum_{k\ne0}w_k\left(2\Re(\bar U_{tk}F_{tk})-\lvert F_{tk}\rvert^2\right),
$$

where $P_k^{\rm raw}$ is the residual power before compensation for translation variance, and $S_t$ the fit score with the observation-energy constant omitted.

**Why can the gradient be averaged first while the power needs an extra term?** At fixed orientation the gradient is linear in the observation (plus a fixed prediction term), so the mean observation can be substituted directly. The power is different: writing each observation as mean plus deviation,

$$
\begin{aligned}
\mathbb E_q\lvert F-U_q\rvert^2
&=\mathbb E_q\lvert(F-\bar U)-(U_q-\bar U)\rvert^2\\
&=\lvert F-\bar U\rvert^2+\mathbb E_q\lvert U_q\rvert^2-\lvert\bar U\rvert^2,
\end{aligned}
$$

where $F=F_{tk}$, $U_q=Y_{nk}e^{i\phi_k(s_{nq})}$, $\bar U=\mathbb E_q U_q$ is the conditional mean, and expectations use the conditional translation probabilities of Op-4. Since $\mathbb E_q(U_q-\bar U)=0$, the cross term vanishes; and since $\lvert U_q\rvert^2=\lvert Y_{nk}\rvert^2$ for every translation, the second term is just $\lvert Y_{nk}\rvert^2$. Expanding a single residual in the same way and subtracting the residual power from the observation power gives the two terms in the parentheses of $S_t$.

The power keeps the DC term; the score is not multiplied by HT weights. If translations are averaged before computing the residual, the variance introduced by translation must be added back. For example, when two equally likely phases are exactly opposite, the mean complex amplitude is zero while the original power is still $\lvert Y\rvert^2$.

The caller of Op-4 therefore adds back $\lvert Y_{nk}\rvert^2-\lvert\mathbb E_q U_{tk}\rvert^2$ with the same HT weights. On ROCm, for 128-pixel boxes with 15 samples per particle, the automatic path first tries compact accumulation; above 384 frequencies it also tries per-axis phase tables. The conditional-translation path selects its implementation explicitly after expanding orientations.

- **Error analysis**
  - **Total-weight conservation identity.** Under three conditions—exact arithmetic; the band lies entirely inside the 3D grid so that interpolation stays in bounds; and 2D samples use the independent half spectrum with the DC term removed—

    $$
    \sum_v \nu_v d_v=2\sum_t\sum_{k\ne0}m_t w_k C_{nk}^2,
    $$

    where $v$ is the voxel index, $d_v$ the row sum of the normal-equation matrix, and $\nu_v$ the 3D half-spectrum multiplicity (1 on the $k_x=0$ plane, 2 elsewhere). The factor 2 arises because each nonzero frequency of the independent half spectrum represents both itself and its conjugate, both of which fall into the full 3D spectrum; on the left, $\nu_v$ restores the stored half of the 3D spectrum to the full spectrum; trilinear weights sum to 1, so both sides equal the total weight on the full spectrum. This identity is used to check that the total weight is consistent before and after back-projection.
  - The reference is an independent CPU FP64 implementation over five sizes ($r=8\ldots22.869$, 480 poses). The $e_2$ of the 4 outputs—gradient, denominator, residual power and pose scores—is $2.40\text{–}2.68\times10^{-8}$. The old PyTorch implementation gives $1.49\text{–}2.96\times10^{-7}$, a per-size ratio of about 6–11. The `fused` and `auto` paths are element-wise identical on all four outputs at all five sizes.
- **Experimental results**
  - Baseline: the old block-wise PyTorch implementation; 66.59× faster at radius 12 (`215.75 → 3.24 ms`).
  - Baseline: the already fused `fused` implementation; a further 1.56× over the five sizes combined in asynchronous mode (`5.790 → 3.702 ms`, 1.45×–1.78× per size); 1.88× at radius 12 in blocking mode.

---

<a id="op-6"></a>

### Op-6　Posterior over global orientation and translation

- **Input**: polar spectra of the particles, polar projections of the reference volume for each viewing direction, translation candidates and translation prior.
- **Output**: the top 16 poses of each particle with their posterior probabilities, and the normalization constant $Z_n$ over all poses.
- **Assumptions**: in-plane angles are sampled uniformly at 256 points per turn; temperature $T>0$; when point-group symmetry is used, the template satisfies that symmetry.

**How does this differ from the classical algorithm?** The direct algorithm stores the scores of all translations, viewing directions and in-plane angles, then normalizes and sorts them together. Here each row first stores its maximum and its sum of exponentials, and only rows that may contain selected poses are recomputed. On the given angular grid the normalization still covers all poses, so the posterior equals that of the direct algorithm. Reserving slots for each translation peak, described later, is an additional candidate-selection rule on top of this.

**How are the top 16 poses and the normalization over all poses obtained together?** Fix one translation and one viewing direction and arrange the 256 in-plane angles as a row. The first pass computes the maximum score of each row and the sum of unnormalized weights over all angles of the row. If the maximum of a row ranks only 17th, then 16 rows each already have a candidate ahead of it, and no pose of this row can enter the top 16. Only the angular scores of selected rows are therefore recomputed; ties are broken by the same index order. Normalization still aggregates all rows.

**Why compute only one quadrant?** Split the cosine terms into even and odd orders $\mathcal C^{\rm e}_j$, $\mathcal C^{\rm o}_j$, and split the negated sine terms likewise into $\mathcal S^{\rm e}_j$, $\mathcal S^{\rm o}_j$. Negating the angle flips the sign of the sines; adding half a turn flips the sign of odd orders. These two rules give the other three quadrants. Omitting the subscript $j$, for $1\le j<64$

$$
\begin{aligned}
X_j&=\mathcal C^{\rm e}+\mathcal S^{\rm e}+\mathcal C^{\rm o}+\mathcal S^{\rm o}, & X_{128+j}&=\mathcal C^{\rm e}+\mathcal S^{\rm e}-\mathcal C^{\rm o}-\mathcal S^{\rm o},\\
X_{128-j}&=\mathcal C^{\rm e}-\mathcal S^{\rm e}-\mathcal C^{\rm o}+\mathcal S^{\rm o}, & X_{256-j}&=\mathcal C^{\rm e}-\mathcal S^{\rm e}+\mathcal C^{\rm o}-\mathcal S^{\rm o}
\end{aligned}
$$

where $j$ is the angle index within the first quadrant, each step corresponds to $2\pi/256$ rad and $128$ steps to half a turn; $X_j$ is the unnormalized correlation at that angle.

For example, step $128-j$ corresponds to the angle $\pi-\theta$ with $\theta=2\pi j/256$. For integer order $h$, $\cos[h(\pi-\theta)]=(-1)^h\cos(h\theta)$ and $\sin[h(\pi-\theta)]=-(-1)^h\sin(h\theta)$. Even-order cosines and odd-order sines therefore keep their sign while the other two terms change sign, giving $\mathcal C^{\rm e}-\mathcal S^{\rm e}-\mathcal C^{\rm o}+\mathcal S^{\rm o}$.

The four axial angles ($j=0,64,128,192$) are computed separately. $X$ is only the correlation term; after restoring its scale, half the template energy is subtracted, the result is divided by the temperature, and the translation log-prior is added:

$$
s_{nqva}=\frac{2\pi X_a/256^2-E_{nva}/2}{T}+\ell_{nq},
$$

where $E_{nva}$ is the CTF-weighted template energy, $T>0$ the temperature controlling the concentration of the posterior, and $\ell_{nq}$ the translation log-prior.

The expression fixes particle, translation and viewing direction, so these subscripts of $X_a$ are omitted. The inverse angular Fourier transform divides the unnormalized harmonic sum $X_a$ by 256 to recover the discrete circular correlation. Multiplying by the angular quadrature step $2\pi/256$ gives $(X_a/256)(2\pi/256)=2\pi X_a/256^2$. Translation changes the phase of the observation but not the template energy, so the four translation peaks can share this part of the computation.

**Why can normalization be done row by row?** From the squared-difference expansion in Section 2, $-D/2$ with the observation-energy constant removed equals the correlation term minus half the template energy, which is the numerator above. For the global normalization constant, the largest exponential factor of each row is factored out:

$$
Z_n=\sum_{q,v,a}e^{s_{nqva}}
=\sum_{q,v}e^{m_{qv}}L_{qv},\qquad
m_{qv}=\max_a s_{nqva},\quad
L_{qv}=\sum_a e^{s_{nqva}-m_{qv}},
$$

where $Z_n$ is the sum of weights over all poses of the particle, $m_{qv}$ the row maximum score, and $L_{qv}$ the sum of exponentials after subtracting the maximum. These two numbers suffice to recover the total weight of the row. Even a row with no pose in the top 16 still contributes $e^{m_{qv}}L_{qv}$.

**Exactness holds only for the given grid and scores.** When merging multiple peaks, one pose is first kept for each translation peak, the remaining slots up to 16 are filled by score, and the posterior mass of each peak is restored. Before using point-group symmetry to reduce the range of viewing directions, the template is checked for that symmetry. Resampling changes the nodes of the discrete integral and is therefore outside the above exactness guarantee.

For example, with four peaks, if the strongest peak alone occupies the global top 16, merging still keeps one pose for each of the other three peaks. The next refinement round can then continue to compare all four positions, and a weak peak is not lost through a single truncation.

- **Error analysis**
  - [Fixed-quantization comparison](V023_DERIVATIONS.md#quantization): accumulation error reduced by 24.73%.
  - [Another final-round comparison](V023_DERIVATIONS.md#replay): accumulation error reduced from $4.5024\times10^{-7}$ to $1.2868\times10^{-7}$, about 71.42%. In this comparison all 3,072 ordered Top-16 positions over six rounds are identical, and the maximum absolute LSE difference is $1.6022\times10^{-4}$. Identical ranking can still coexist with differences in probability values.
- **Experimental results**
  - Mirrored `8×256` vs. the original `256` implementation: 2.96× (`2,651.6 → 897.1 ms`).
  - Four quadrants + real FFT: a further 1.086× (`939.7 → 865.0 ms`).
  - Four-peak shared preparation: 1.40×; jointly shared energy with fixed permutation: 1.11×; remeasured at the default production entry point: 1.052×.
  - First-round translation marginalization: 1.22× for the direct-copy version, 1.94× for the fused-reduction version.

---

<a id="op-7"></a>

### Op-7　Local pose refinement and per-particle defocus refinement

- **Input**: current orientation $R_n$ and translation $s_n$, local trial rotations $\{Q_j\}$, symmetric translation offsets $\{\pm\delta_q\}$ and defocus offsets $\{\pm\Delta\}$, the reference volume.
- **Output**: the residual of each local candidate; the caller selects the best pose and defocus.
- **Assumptions**: offset candidates are symmetric about zero (otherwise the regular computation is used); the defocus update changes only the defocus common to both principal axes, leaving the astigmatism difference unchanged.

**How does this differ from the classical algorithm?** Direct grid search computes the residual for each offset separately. Here positive and negative offsets are paired and share their even part. When defocus is updated, slices can be reused as long as orientation and reference volume are unchanged, but the CTF-dependent scores must be recomputed. Both methods compare the same set of candidates.

**Which quantities must be recomputed when defocus changes?** With reference volume and local orientation fixed, the central slice does not change. The local search can cache the slices and rescore once after the CTF is updated. The cache serves only one rescoring; when the geometry changes or space is insufficient, slices must be re-extracted. For a pair of opposite translations, the cosine terms are equal and the sine terms opposite, so they can share one summation.

Try a set of small rotations $Q_j$ around the current orientation $R_n$ and let $S_{njk}=\mathcal I_V(R_nQ_j(k_x,k_y,0)^\top)$. For each candidate slice, compare the weighted residual near the base translation:

$$
D_{njq}=\sum_k w_{nk}\left|C_{nk}S_{njk}-Y_{nk}e^{i\phi_k(s_n+\delta_q)}\right|^2,
$$

where $Q_j$ is a local trial rotation, $\mathcal I_V$ denotes interpolation in the 3D spectrum, $s_n$ is the base translation, and $\delta_q$ the relative offset (px). Unlike Op-3, the per-frequency noise precision $w_{nk}$ is used here.

Let $\chi=\overline{C_{nk}S_{njk}}\,Y_{nk}e^{i\phi_k(s_n)}$ be the complex correlation at the base position and $\psi=\phi_k(\delta_q)$ the phase introduced by the offset. The real correlation of Section 2 becomes $\Re(\chi e^{\pm i\psi})=\Re(\chi)\cos\psi\mp\Im(\chi)\sin\psi$, where $\Im$ takes the imaginary part. Accumulating the cosine and sine terms separately and then adding and subtracting once gives the scores of both positions.

At fixed orientation and translation, adding $\Delta$ to the defocus of both principal axes leaves the astigmatism difference unchanged. The phase increment at frequency $k$ and the updated CTF are

$$
x_k=\pi\lambda\Delta\,\frac{k_x^2+k_y^2}{(D_0p_x)^2},\qquad
C_k(\Delta)=c_{0k}\cos x_k+c_{1k}\sin x_k,
$$

where $\lambda$ is the electron wavelength (Å), $\Delta$ the defocus increment (Å), $p_x$ the original pixel size (Å/px), and $x_k$ the phase increment (rad). $c_{0k}$ is the original CTF; $c_{1k}$ is the quadrature component obtained by advancing the phase of the original CTF by a quarter period. Below, $U_k$ and $S_k$ denote the aligned observation and the slice value at fixed orientation.

Substituting into $\sum_k w_k\lvert U_k-C_k(\Delta)S_k\rvert^2$: the cross term gives single angles, and the squared CTF gives a constant and double-angle terms, so a pair of opposite defocus offsets can share the even part. The function returns the residual of each candidate, and the caller selects the minimum.

For example, with 17 symmetric defocus candidates, the zero offset is computed separately and the rest form 8 pairs. After the defocus update, poses can be compared again on the same local grid.

**Which terms do opposite defocus offsets share?** At the same frequency, a negative offset changes only the sign of the sine term. Expanding the square with double-angle formulas:

$$
\begin{aligned}
C_k(\pm\Delta)^2
&=(c_{0k}\cos x_k\pm c_{1k}\sin x_k)^2\\
&=\tfrac12(c_{0k}^2+c_{1k}^2)
+\tfrac12(c_{0k}^2-c_{1k}^2)\cos(2x_k)
\pm c_{0k}c_{1k}\sin(2x_k),
\end{aligned}
$$

where $x_k$ is computed for $+\Delta$, and the upper and lower signs correspond to the two opposite offsets. Multiplying by $\lvert S_k\rvert^2$ and adding $\lvert U_k\rvert^2-2C_k(\pm\Delta)\Re(\bar U_k S_k)$ gives the squared residual at one frequency. The constant and cosine terms need to be accumulated only once; the two results differ only through the sine terms.

- **Error analysis** (references are independent FP64 implementations)
  - Paired local cone: maximum relative difference $5.52\times10^{-8}\text{–}1.08\times10^{-7}$; rescoring across the CTF cache agrees value by value with full recomputation.
  - Paired 1D defocus: maximum relative difference $8.524\times10^{-8}$ (maximum absolute difference $1.71\times10^{-13}$ in the FP64 case); the best defocus agrees for 32/32 particles.
  - A shell-merging alternative (`paired_shell`) took about twice as long because of scatter and grouping overhead (`1.63 → 3.37 ms`), so `method="paired"` is the default.
- **Experimental results** (baseline: unpaired direct grid search)
  - Paired local cone: 2.10×–2.34× on synthetic `64²` data; 1.27×–1.56× on real `EMPIAR-10335` batches. In the full defocus-rescoring pipeline with cross-CTF projection reuse added: 1.41× (`11.152 → 7.936 ms`).
  - Paired 1D defocus: 3.62×–4.31× on synthetic and real batches (e.g. `7.042 → 1.634 ms`).

---

<a id="op-8"></a>

### Op-8　Posterior-weighted back-projection for 3D reconstruction

- **Input**: joint posterior $p_{tq}$ over orientation and translation for each particle, observed spectra, CTF, noise precision $w_k$.
- **Output**: the reconstruction numerator (sum of weighted observations) and denominator (accumulated weight) on the 3D frequency grid. The regularized solve is performed in a later step.
- **Assumptions**: all translations of the same orientation share one set of interpolation coefficients; the posterior is normalized.

**How does this differ from the classical algorithm?** Per-pose back-projection writes the contribution of each translation of an orientation separately into the same voxels. Here the translations are first summed with weights in the 2D frequency domain, followed by a single 3D back-projection for the orientation. For the same posterior and interpolation weights, this reordering gives the same result in exact arithmetic, preserving both the phase cancellation and the total probability in the denominator.

**How are uncertain poses used in the reconstruction?** Each candidate pose contributes a share of the observation according to its posterior probability. For an orientation $t$, the complex phases of the translations summed with joint posterior weights are denoted $M_{tk}$, and the corresponding total probability $\rho_t$. Taking local search as an example, $s_n$ is the existing translation and $\delta_q$ the relative translation to be tried:

$$
M_{tk}=\sum_q p_{tq}e^{i\phi_k(\delta_q)},\qquad
\rho_t=\sum_q p_{tq},
$$

where $p_{tq}$ is the joint posterior probability of orientation $t$ and translation $q$ for the current particle, and $\rho_t$ the orientation probability after marginalizing translation. $M_{tk}$ already contains this probability and need not be multiplied by it again.

The following two terms are placed back onto the 3D frequency grid along the central slice with the interpolation weights:

$$
\underbrace{w_k C_{nk}Y_{nk}e^{i\phi_k(s_n)}M_{tk}} _ {\text{weighted observation}},\qquad
\underbrace{w_k C_{nk}^2\rho_t} _ {\text{accumulated weight}},
$$

where the first term enters the reconstruction numerator and the second the denominator, corresponding to the data and weight arrays of the RELION back-projector.

**Why can translations be combined before a single back-projection?** For a fixed orientation and frequency, translation does not change the position of the slice in the 3D grid. Using the linearity of the phase in the shift, the quantities independent of $q$ are taken outside the sum:

$$
\begin{aligned}
\sum_q p_{tq}w_k C_{nk}Y_{nk}e^{i\phi_k(s_n+\delta_q)}
&=w_k C_{nk}Y_{nk}e^{i\phi_k(s_n)}
\sum_q p_{tq}e^{i\phi_k(\delta_q)},\\
\sum_q p_{tq}w_k C_{nk}^2&=w_k C_{nk}^2\sum_q p_{tq},
\end{aligned}
$$

where the two sums on the right are $M_{tk}$ and $\rho_t$. Because all translations use the same interpolation coefficients, "sum first, then apply interpolation coefficients" is equivalent to "back-project each translation, then add". When the orientation changes, the interpolation positions generally change too and must be handled separately.

Phases of different translations may cancel each other, while the accumulated weights always add. In the global search each candidate carries its own translation, and the base translation is set to zero. The local implementation applies a floor of $10^{-8}$ to the incoming total probability. The code caches the conjugate of the weighted observation and conjugates again before writing, so the overall phase sign agrees with the equation above.

For the nine-point grid of a center plus four pairs of opposite offsets, multiplying the probability sum of each pair by the cosine and the probability difference by the sine gives the complex phase sum directly:

$$
M_{tk}=p_{t0}+\sum_{j=1}^4[(p_{tj}^++p_{tj}^-)\cos\phi_k(\delta_j)+i(p_{tj}^+-p_{tj}^-)\sin\phi_k(\delta_j)],
$$

where $p_{t0}$ is the joint probability of the center point, and $p_{tj}^+$ and $p_{tj}^-$ correspond to offsets $+\delta_j$ and $-\delta_j$ of pair $j$.

Derivation: for one pair let $\phi=\phi_k(\delta_j)$. Multiplying $e^{\pm i\phi}=\cos\phi\pm i\sin\phi$ by $p_{tj}^\pm$ and adding, the real part carries the probability sum and the imaginary part the probability difference. The center point has zero phase, leaving $p_{t0}$ alone.

If only shifts of 1 px to the left and 1 px to the right are possible, with equal probability, the two sine terms cancel. At low frequency the cosine is close to 1, so the particle still provides reliable low-frequency information; at frequencies where the phase difference approaches half a period, the complex amplitude approaches zero. Translation uncertainty thus affects different frequencies differently.

To reduce concurrent-write conflicts on low-frequency voxels, eligible paths split the internal grid into eight parts that are accumulated separately and merged at the end, with conjugate symmetry restored on the half-spectrum boundary.

- **Error analysis**
  - The reference is an independent CPU complex128 implementation with explicit conjugation (including the `192³` case with `1.5×` oversampling). The old version accumulates in FP32, with numerator and denominator $e_2$ of $7.09\times10^{-7}\text{–}4.39\times10^{-6}$; the new version accumulates in FP64, with $e_2$ of $1.14\times10^{-15}\text{–}7.50\times10^{-15}$ and maximum absolute error $\le5.86\times10^{-14}$, a reduction of about 8–9 orders of magnitude. The improvement comes mainly from raising the accumulation precision from FP32 to FP64; the new error is at the level of double-precision rounding.
- **Experimental results** (baseline: the old back-projection)
  - Global wide / narrow M-step: 6.15× / 3.55× (`24.59 → 4.00 ms`, `26.21 → 7.39 ms`).
  - Local `128³`, `128³` after defocus update, `192³` oversampled: 1.73×, 1.93×, 1.80×.
  - `factorized` vs. `scatter64`: a further 1.096× over 6 global M-step sizes (1.20×–1.31× at low radii), and a further 1.030× for local `192³`.

---

### Appendix A: Auxiliary APIs verified in the same period (not Op-1…Op-8)

The following two items were verified together with Op-8 but do not belong to any of the operators above:

- Full 2D EM statistics reduction: 1.52× faster, numerator error reduced from $1.13\times10^{-5}$ to $1.18\times10^{-6}$.
- Rigid-body transport tangent vectors: 4 real rFFTs instead of 18 complex FFTs, 5.57× faster on CPU, relative difference $5.93\times10^{-16}$.

### Appendix B: Runtime execution configuration (not an operator): asynchronous submission on Windows-native ROCm

This item concerns host–device scheduling and runtime defaults; it is neither a mathematical operator nor a GPU operator and is therefore described separately. The test platform is Windows-native ROCm 7.13 (`HIP 7.13.99004`); the project also supports Linux (ROCm 7.2+).

- **Default policy**: if the environment variables are not set explicitly, the training and refinement entry points enable asynchronous kernel submission by default (`HIP_LAUNCH_BLOCKING=0`, `AMD_SERIALIZE_KERNEL=0`) while keeping per-segment event synchronization; explicitly set debug options take precedence.
- **Correctness**: 4 independent processes in cross rotation, with buffers prefilled with NaN to detect stale reads, 2,048 tests in total, all passed. In asynchronous mode all E-step outputs are bitwise identical by SHA-256; the M-step $e_2$ against CPU FP64 is $\le4.754\times10^{-15}$, and in-process replay differences are $\le1.865\times10^{-16}$.
- **Timing**: data are the `EMPIAR-10335` $D_2$ fundamental domain, single-batch full chain (E-step + M-step + statistics) for rounds 1, 2 and 6. After removing blocking submission, times shrink to 1/1.50, 1/2.22 and 1/1.92 of the original (R1 `329.3 → 219.7 ms`, R2 `110.4 → 49.8 ms`, R6 `53.6 → 27.9 ms`). With experimental deferred synchronization and same-stream readback, R6 drops to `23.16 ms`.

## 6. End-to-end experiments, ablations and diagnostic records

> [!IMPORTANT]
> Resolution reporting convention: half-map resolution uses the $\mathrm{FSC}=0.143$ threshold (Rosenthal & Henderson, 2003) with phase-randomization correction (Chen et al., 2013). Map-to-model FSC should use the 0.5 threshold; map-to-model values at 0.143 cannot be compared directly with half-map resolution.

### 6.1 Prior-free blind reconstruction of the 80S ribosome (`EMPIAR-10028`, 93,396 particles, $C_1$, single RX 9070 XT)

Conditions: no pose prior, translation prior or external reference (`prior_pose/translation/external_ref = False`).

| Stage | Key configuration | Stage time (s) | Share of total | Progress and check metrics |
|---|---|---:|---:|---|
| Stage 0 (Half 1 + Half 2) | Analytic centering + half turn + harmonic reuse + gauge center | `1,301.54` | 45.3% | Half 1: `687.54 s`; Half 2: `614.00 s` |
| Phase 1 ($C_1$, white-noise initialization, `128³`) | 730 steps, $V=512\to3072$, compact partitioned HT gradient | `277.63` | 9.7% | Builds a low-frequency 80S initial model without priors |
| Phase 2 (global polar) | `global_1..3` (two half sets independent) | `448.75` | 15.6% | Half 1: `200.40 s`; Half 2: `248.36 s` |
| Phase 3 (local refinement, `128³→360³`) | `local_1..6`, paired local cone + double-precision back-projection | `627.32` | 21.8% | Unmasked resolution: `11.57 → 7.58 → — → 3.90 → 3.78 → 3.78 Å` (no valid 0.143 crossing in round 3) |
| Final refinement + 1D CtfRefine + post-processing | Symmetric paired 1D defocus + Guinier sharpening and mask correction | `218.21` | 7.6% | Unmasked `3.649 Å`; $\mathrm{FSC_{true,0.143}}$ = `3.119 Å` ($B_{\rm G}=-119.4\text{ Å}^2$) |
| End-to-end total | — | `2,873.47` (`47m 53s`) | 100% | Peak memory `4.08 GiB` |

Map-to-model check: after rigid-body fitting to `3J79+3J7A`, the map-to-model FSC is `2.69 Å` at the 0.143 threshold. The available rigid-body fit report does not give the resolution at 0.5. The median local CC over 774 aromatic rings is 0.768.

### 6.2 Ablation chain for 52 kDa streptavidin with 4 px random perturbation (`EMPIAR-10335`, 11,402 particles, $D_2$, single RX 9070 XT)

Conditions: random radial translation perturbations of 3.5–4.5 px applied to the particles. Each row adds changes on top of the previous one; speedups in parentheses are relative to the baseline row of the same phase.

| Phase and configuration | Key operator change | Wall time (s) | Peak memory | Check metric (Phase 1: translation posterior width σ, px; Phase 2/3: $\mathrm{FSC}_{\mathrm{true},0.143}$ / unmasked, Å) |
|---|---|---:|---:|---|
| P1 baseline (old Q49 E-step + HT, global $V=4096$) | Historical starting point | `330.93` | `2.81 GiB` | σ = 0.75 px after 600 steps |
| P1 + `marginal_draw` | Four-quadrant conditional sampling + viewing-direction-major + translation-contiguous FP32 | `181.23` (1.83×) | `1.97 GiB` | σ = 0.74 px after 600 steps |
| P1 + automatic $D_2$ fundamental domain ($V=1024$) | Adds automatic symmetry switching and spherical fundamental domain | `108.53` (3.05×) | `1.96 GiB` | σ = 0.55 px after 600 steps (symmetry-check residual $4.03\times10^{-6}$) |
| P2 baseline (global $V=4096/8192$ + `scatter64`) | 4-peak search | `565.89` | — | `2.755 Å` (unmasked `2.804 Å`) |
| P2 + soft prior $S_{\rm mean}$ (95%/5%) | Mixture prior inheriting the Phase 1 mean | `526.84` | — | `2.758 Å` (unmasked `2.807 Å`) |
| P2 + symmetric fundamental-domain sampling | $D_2$ fundamental domain (1024/2048) | `351.45` | — | `2.728 Å` (unmasked `2.759 Å`) |
| P2 + inherited $D_2$ + four-quadrant angular scoring | Adds four quadrants + real FFT | `272.23` | — | `2.737 Å` (unmasked `2.769 Å`) |
| P2 final (+ round-4 peak selection and four-peak shared preparation / energy) | All new Phase 2 operators | `242.94` (2.33×) | — | `2.727 Å` (128-repeat robust estimate `2.699 Å`; unmasked `2.759 Å`) |
| P3 final (paired local cone / defocus + `1.5×` partitioned FP64 M-step) | All new Phase 3 operators | `97.23` (compute `84.09 s`) | `1.13 GiB` | Native `128³`: robust estimate `2.639 Å` (single mask `2.589 Å`, MC95 `2.585–2.641 Å`); `1.5×` oversampled: `2.649 Å` (MC95 `2.647–2.651 Å`) |
| Unperturbed, known-center control (`known_q1`) | Control without translation perturbation, not an upper bound | P2 `56.83` + P3 `102.39` | `1.13 GiB` | P2 `2.739 Å`; P3 native `2.786 Å`. Each value uses eight high-frequency phase randomizations to correct the FSC of a single reconstruction. The perturbed run’s `2.639 Å` estimate uses a fixed mask and 128 randomizations. The searches also differ, so the resolution difference cannot be attributed to the perturbation alone. |

σ is the median translation posterior width across particles in the batch at step 600. Each particle’s width is $\sqrt{(\operatorname{Var}(s_x)+\operatorname{Var}(s_y))/2}$, where $s_x$ and $s_y$ are the translation components and the variances are taken under that particle’s marginal translation posterior. The true perturbation is not used.

> **Check against the atomic model `6J6K`:** the native `128³` map, after hand correction, was rigid-body fitted to the official `6J6K` tetramer with zero atomic movement. Global $\mathrm{CC}_{\rm mask}=0.8070$; the map-to-model FSC is `2.93 Å` at the 0.5 threshold (`2.37 Å` at 0.143, not compared with half-map resolution per the convention above). The median local correlation over 56 aromatic residues is 0.847, with mean ring density 9.95σ; e.g. `TRP75` 0.917, `TRP92` 0.909, `PHE29` 0.903, `TRP21` 0.889.

### 6.3 Stage 0 diagnostics for a 52 kDa small protein on the raw blind stack and cross-protein preprocessing design

For low-SNR small proteins (about 50 kDa) on raw blind stacks without a centering prior, Stage 0 is the main bottleneck. We ran several diagnostic comparisons and, based on them, designed a cross-protein preprocessing workflow whose parameters are set automatically from physical scale. Prototypes and diagnostic modules are local and in `triton_cryoem/legacy/`, and **have not yet been released as a formal independent-half-map 3D workflow**.

1. **Parameters set by physical scale**: instead of fixing box size (`128 px`), pixel size (`1.072 Å/px`) or symmetry, the user provides the molecular weight or effective diameter of the complex, from which the following are derived automatically: coarse-centering tolerance (8% of the diameter); effective translation search range (the smaller of "1/4 of the field of view" and "clearance from particle to box edge", covering 75% for regular particles and extended to the full range for particles near the edge); target cutoff resolution of the initial model (6 Å by default, limited by 24 frequency shells and $D/2-2$).
2. **Three-step workflow: 2D classification → initial model → re-search with fixed projections**:
   - **Initial screening**: 2D classification from scratch on the full stack; a high-confidence subset is selected based on consecutive classification stability, a class-posterior threshold (0.95), and agreement between lowest-band and full-band translations.
   - **$C_1$ random-noise initial model**: a single pre-alignment of the selected subset only, then an initial model fitted from pure noise with mixed 49-point translation quadrature. The 49 points consist of 25 local nodes and 24 global nodes in absolute original-image coordinates (covering ±32 px, with area weights corrected for the merged sampling density). High symmetry is not imposed automatically.
   - **Re-search of the full stack with fixed projections and re-screening**: fixed 2D projections and gains are generated from this initial model, the original full stack is searched again for 6 rounds, class averages are computed separately, and the output stack is re-screened (keeping the original spectra, CTF, half-set labels and single total shift, without repeated interpolation).
3. **Numerical robustness fixes across box sizes**: static review and synthetic box tests ($D=48,64,96,160$) showed that at $D=96$, single-precision `fftfreq * D` has a floating-point deviation of up to $4.77\times10^{-7}$ on the first 9 grid points, causing the integer-grid check of the coarse search to fail and reject. Explicit integer detector coordinates are now used and projection grid points are rounded; the 128-point-specific WMMA path falls back to generic resampling when sizes do not match.
4. **Independence and validation limits**: the shared initial model and full-stack back-projection couple information between the two half sets, **so the preprocessing output cannot be claimed to have independent half-map FSC**. GPU classification quality on other real proteins remains to be measured in the next phase.

| Diagnostic experiment (`EMPIAR-10335` raw blind stack) | Compared variable | Measured result | Interpretation |
|---|---|---|---|
| Wide-window stable centroid (K=24, 11,402 particles) | `wide_local_v3` vs. `stable_class_center_shift` | The class absorbing most particles changes from class 14 to class 7; reliable-particle fraction 66.51% → 71.34% (+4.83 percentage points); net hits gained +1,183 particles (10.38% of total). Reliability uses the two-round posterior stability test in Op-1. A hit requires a distance of at most 4 px from the withheld reference translation. | With the finite-difference feedback-gain bound satisfying $\gamma_{\rm fb}<1$, centroid stability improves |
| Integration of joint consistency and gauge center | `stable_v4` → `joint3` → `+ gauge + reuse` | Harmonic reuse reduces compute time from `594.3 s` to `555.2 s`; with `gauge` added, hits on the low-SNR small protein regress (+1,547 / −2,115) | The gauge translation of the template is sensitive to low-SNR particles near the edge |
| Full-stack re-search with a fixed initial model and 24 projections (viewing directions, distinct from the 24 global translation nodes in Q49) | Four cycles of model building and re-search, each with six full-stack search rounds using the current model’s fixed projections | Compared with the direct run, rerunning full-stack Phase 1 after pre-centering from cycle 2 reduced the median angular error on the evaluation subset from 64.54° to 11.92° and increased the number of particles within 4 px from 5,025 to 9,256. The cycle 4 search itself had 8,959 hits. A group of 108 particles remained stably miscentered across cycles 3 and 4 (median offset 21.67 px in cycle 4). | Far-offset local minima of small proteins are highly self-consistent and hard to recover with regular local re-search |
| Label-free weakly supervised pre-search CNN pilot | 1,639 held-out particles, CPU comparison | Analytic translation scoring accepts 33.6% (median error 3.20 px, fine-grid coverage 10.4% → 26.9%); weakly supervised training reduces the loss by 0.771 nats but lowers acceptance to 9.15% | The analytic model is effective as an adjustable prior; calibration of the weakly supervised model on small proteins still requires cross-protein data augmentation |

## References

- Chen, S. et al. (2013). High-resolution noise substitution to measure overfitting and validate resolution in 3D structure determination by single particle electron cryomicroscopy. *Ultramicroscopy* 135, 24–35.
- Duffield, N., Lund, C. & Thorup, M. (2007). Priority sampling for estimation of arbitrary subset sums. *J. ACM* 54(6), 32.
- Horvitz, D. G. & Thompson, D. J. (1952). A generalization of sampling without replacement from a finite universe. *J. Am. Stat. Assoc.* 47, 663–685.
- Kool, W., van Hoof, H. & Welling, M. (2019). Stochastic beams and where to find them: The Gumbel-top-k trick for sampling sequences without replacement. *ICML*.
- Punjani, A., Rubinstein, J. L., Fleet, D. J. & Brubaker, M. A. (2017). Algorithms for rapid unsupervised cryo-EM structure determination. *Nat. Methods* 14, 290–296.
- Rosenthal, P. B. & Henderson, R. (2003). Optimal determination of particle orientation, absolute hand, and contrast loss in single-particle electron cryomicroscopy. *J. Mol. Biol.* 333, 721–745.
- Scheres, S. H. W. (2012a). A Bayesian view on cryo-EM structure determination. *J. Mol. Biol.* 415, 406–418.
- Scheres, S. H. W. (2012b). RELION: implementation of a Bayesian approach to cryo-EM structure determination. *J. Struct. Biol.* 180, 519–530.
