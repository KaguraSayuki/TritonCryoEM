# Derivations for the active operators in v0.2.3

[Return to the operator descriptions](V023_ACTIVE_OPERATORS.md) · [中文版](V023_ACTIVE_OPERATORS_ZH.md) · [数学符号对照表 / Notation](V023_OPERATOR_NOTATION.md)

<a id="centering"></a>

## Op-2 · Computing the center score for all translations

For one particle, the observation, CTF and noise precision at a given frequency are the same for every trial translation. Multiply them first. The remaining dependence on translation is a Fourier phase, so a single inverse transform gives all positions for one template channel.

$$
\begin{aligned}
A_k &= Y_k C_k w_k,\\
h_j(s)&=\sum_k A_k T_{jk}\exp(2\pi i\,k\cdot s/D_0)
       =\mathcal F_{\mathrm{sum}}^{-1}\lbrack A T_j\rbrack(s).
\end{aligned}
$$

Here $k$ is a frequency in cycles per box, $Y_k$ the complex observation, $C_k$ the real CTF, $w_k$ the noise precision, and $A_k$ their product. The displacement $s$ and box width $D_0$ are in original pixels. The index $j$ selects the circular, cosine or sine template $T_j$. The sum is over the full frequency grid, $i^2=-1$, and $\mathcal F_{\mathrm{sum}}^{-1}$ denotes the unnormalized inverse transform. The implementation stores one half-spectrum and restores the conjugate terms with an inverse real FFT.

The cosine and sine channels describe an ellipse of arbitrary in-plane orientation because $\cos 2(\theta-\alpha)=\cos 2\theta\cos 2\alpha+\sin 2\theta\sin 2\alpha$, where $\theta$ is the frequency angle and $\alpha$ the ellipse orientation. This replaces a separate template for each angle with two coefficients. For Gaussian coefficients, completing the square gives

$$
\int_{\mathbb R^2}\exp\left(a^\top v-\tfrac12 a^\top G a\right)\,d^2a
=\frac{2\pi}{\sqrt{\det G}}\exp\left(\tfrac12 v^\top G^{-1}v\right).
$$

Here $a$ contains the two shape coefficients, $v$ is the vector of correlations after subtracting the circular template's contribution, and $G$ is the positive definite shape Gram matrix plus the prior precision. Translating the integration variable by $G^{-1}v$ leaves the integral of the centered Gaussian unchanged. Since $G$ is fixed for the particle, the determinant cancels when comparing translations. Adding the circular correlation to the log integral leaves just two score channels.

The [implementation](../triton_cryoem/cnn_center.py) uses the common frequency index to decide which products to reuse. It does not evaluate a geometric cost.

<a id="gradient"></a>

## Op-5 · Bounding the grid touched by the gradient

The CTF depends on the particle and frequency. All sampled orientations of a particle can reuse it, while the rotated slice values must still be evaluated separately. To allocate an accumulation buffer, bound the coordinates of each rotated frequency before interpolation.

$$
u_j=R_{j1}k_x+R_{j2}k_y,\qquad
|u_j|\le \sqrt{R_{j1}^2+R_{j2}^2}\,\sqrt{k_x^2+k_y^2}
\le r\max(1,\eta).
$$

Here $u_j$ is the $j$th Cartesian coordinate of the rotated point, $R$ the rotation matrix, $(k_x,k_y)$ a frequency on the slice, $r$ the largest retained frequency radius and $\eta$ the maximum two-entry row norm across all sampled rotations and all three rows. The first bound is the Cauchy–Schwarz inequality. For an exact rotation the row norm in the first two columns cannot exceed one.

Trilinear interpolation reaches the next integer grid point on each axis. Allowing one additional grid point for rounding gives

$$
L=\lfloor r\max(1,\eta)\rfloor+2,\qquad
M=(L+1)(2L+1)^2.
$$

Here $L$ is the buffer extent and $M$ the number of stored voxels per partition. Hermitian symmetry allows the first coordinate to run from 0 to $L$. The other two run from $-L$ to $L$. For $r=12$ and $\eta\le1$, this gives $15\times29^2=12\,615$ voxels. Every interpolation corner still contributes. A full grid is used when the compact range is too large.

See the [gradient implementation](../triton_cryoem/_mstep.py).

<a id="search"></a>

## Op-3 and Op-6 · Reusing slices and retaining the best poses

For one orientation, translating the observation multiplies its spectrum by a unit-modulus phase. Expanding the residual separates the two energies from the term that changes with the translation.

$$
\sum_k w_k |F_k-Y_ke^{i\phi_k(s)}|^2
=\sum_k w_k(|F_k|^2+|Y_k|^2)
-2\operatorname{Re}\sum_k w_k\overline{F_k}Y_ke^{i\phi_k(s)} .
$$

Here $F_k$ is the CTF-modulated reference slice, $Y_k$ the observation, $w_k$ the frequency weight and $\phi_k(s)$ the phase for displacement $s$ at frequency $k$. The bar denotes complex conjugation and $\operatorname{Re}$ takes the real part. Op-3 can reuse the slice across shifts. The template energy must be retained when comparing orientations.

Op-6 also needs the normalization over every candidate. For each translation and viewing direction, a row contains scores for all in-plane angles. Factoring out the largest score in each row gives

$$
m_r=\max_a s_{ra},\qquad
z_r=\sum_a e^{s_{ra}-m_r},\qquad
\log Z=m+\log\sum_r e^{m_r-m}z_r,\quad m=\max_r m_r.
$$

Here $r$ indexes rows, $a$ indexes angles, $s_{ra}$ is a log score, $m_r$ the row maximum, $z_r$ the scaled row sum, $m$ the overall maximum and $Z$ the sum of exponentiated scores. Every row contributes to $Z$.

For the top 16 poses, a row outside the best 16 row maxima already has at least 16 poses ahead of its best angle, one from each higher-ranked row. With the same tie-breaking order in both passes, it cannot contribute a winner. Recomputing all angles in the retained rows still allows all 16 winners to come from a single row.

See the [row selection code](../triton_cryoem/_polar_row_topk.py).

<a id="backprojection"></a>

## Op-8 · Summing translations before back-projection

At fixed particle, orientation and frequency, a translation changes the phase of the observation while leaving the interpolation cell and its eight weights unchanged. Linearity allows the sum over translations to be taken first.

$$
\begin{aligned}
\sum_q p_q\,\lambda_e w C Y e^{i\phi(s+\delta_q)}
  &=\lambda_e w C Y e^{i\phi(s)}
    \sum_q p_q e^{i\phi(\delta_q)},\\
\sum_q p_q\,\lambda_e w C^2
  &=\lambda_e w C^2\sum_q p_q.
\end{aligned}
$$

Here $q$ labels candidate shifts, $p_q$ is the joint posterior mass of the fixed orientation and shift $q$, $s$ the base shift, $\delta_q$ its offset, and $\phi$ the phase at the chosen frequency. The interpolation weight of corner $e$ is $\lambda_e$, $w$ is noise precision, $C$ the real CTF and $Y$ the complex observation. The first line contributes to the reconstruction numerator and the second to its weight. The sum of the $p_q$ is the posterior mass of this orientation.

For opposite offsets, the phases are complex conjugates. Their weighted sum is $(p_++p_-)\cos\theta+i(p_+-p_-)\sin\theta$, where $p_+$ and $p_-$ are the two masses and $\theta$ is the phase of the positive offset. The sine term remains whenever the masses differ. The combined numerator and weight can now be distributed once to the eight corners.

See the [implementation](../triton_cryoem/_mstep.py).

<a id="quantization"></a>

## Op-6 · Separating accumulation error from input rounding

The two-particle comparison used the same 128 viewing directions and 25 shifts for both implementations. A double-precision reference evaluated the same rounded half-precision coefficients and basis functions. Holding these inputs fixed isolates the error introduced by the subsequent arithmetic.

$$
e_2=\frac{\lVert s-s_{\mathrm{ref}}\rVert_2}{\lVert s_{\mathrm{ref}}\rVert_2},
\qquad
1-\frac{1.686591\times10^{-7}}{2.240780\times10^{-7}}\simeq 24.73\%.
$$

Here $s$ is the computed vector of angle scores, $s_{\mathrm{ref}}$ the reference vector and $e_2$ the relative Euclidean error. The ratio compares the new error with the original one. Against a reference computed before rounding the angular inputs, the corresponding errors were $2.54842094\times10^{-4}$ and $2.54841996\times10^{-4}$. The comparison therefore supports a reduction in accumulation error only.

<a id="replay"></a>

## Op-6 · Interpreting the GPU replay

The six-round replay restored saved inputs for each round. It compared the 16 ordered positions for 32 particles per round, giving $6\times32\times16=3\,072$ positions. All matched. The log normalizer still changed by up to $1.6022\times10^{-4}$ because it includes every angle, including candidates outside the retained set.

A separate final-round check fixed the prepared input and the half-precision operands, changing only angular synthesis and reduction. The relative error against double-precision arithmetic on those operands fell from $4.5024\times10^{-7}$ to $1.2868\times10^{-7}$, a decrease of about 71.42%. This check used different inputs from the two-particle comparison above. The two percentages describe separate experiments.

In the timing measurements, each implementation ran once to warm up at each setting. The runs alternated execution order and synchronized before and after each call. The reported wall times are medians of eight measurements for each E-step and 19 for the Phase 2 back-projection.
