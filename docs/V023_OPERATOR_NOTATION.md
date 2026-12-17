# 数学符号对照表 / Mathematical notation

[当前活跃算子数学实现](V023_ACTIVE_OPERATORS_ZH.md) · [English](V023_ACTIVE_OPERATORS.md)

公式按 $(x,y)$ 排列，位移数组通常按 $(dy,dx)$ 存储，频率数组按 $(k_x,k_y)$ 存储。正向傅里叶变换取负指数。图像右移 1 px 后，在 $k_x=1$ 处乘 $e^{2\pi i/D_0}$ 即可校正。按当前盒像素量位移时分母改用 $D$。半谱重数只计一次，各式采用相应的采样布局。

Equations use $(x,y)$. Shift arrays generally store $(dy,dx)$ and frequencies use $(k_x,k_y)$. The forward transform uses a negative exponent. Alignment therefore applies a positive phase. Use the box width matching the shift units and count each conjugate pair only once when applying multiplicity.

## 坐标、相位与半谱 / Coordinates, phase and half-spectrum

| 符号 / Symbol | 中文含义与单位 | English |
|---|---|---|
| $n$ | 颗粒编号 | Particle index |
| $N$ | 本批参与平均的颗粒数，展开取向后仍按原颗粒数归一 | Original batch size before expanding orientations |
| $k$ | 二维傅里叶频点，每盒周期数 | Spatial frequency in cycles per box |
| $k_x$ | 水平频率分量 | Horizontal frequency |
| $k_y$ | 竖直频率分量 | Vertical frequency |
| $D_0$ | 定义位移的原图盒边长，px | Original box width in pixels |
| $D$ | 当前计算盒边长，px | Working box width in pixels |
| $p_x$ | 原图像素尺寸，Å/px | Original pixel size |
| $s$ | 二维平移向量，px | In-plane shift |
| $s_x$ | 水平位移，px | Horizontal shift |
| $s_y$ | 竖直位移，px | Vertical shift |
| $s_n$ | 颗粒的基准平移，px | Base shift |
| $s_{nq}$ | 第 q 个候选的完整平移，px | Trial shift |
| $\delta_q$ | 相对基准的平移增量，px | Shift offset |
| $\phi_k(s)$ | 将观测移回原点所用的相位，rad | Alignment phase |
| $Y_{nk}$ | 颗粒观测的复傅里叶系数 | Observed Fourier coefficient |
| $C_{nk}$ | 该颗粒的有符号实数对比度传递函数（CTF） | Signed contrast transfer function |
| $\mathcal K$ | 频带内补齐共轭频点后的完整二维频率网格 | Full in-band 2D frequency grid |
| $w_{nk}$ | 逐颗粒噪声精度（方差倒数），不含半谱重数 | Particle-specific noise precision, excluding multiplicity |
| $w_k$ | 仅随频点变化的噪声精度（Op-5、Op-8 中 $w_{nk}=w_k$） | Frequency-only noise precision |
| $\nu_k$ | 二维半谱重数：$k_x=0$ 列为 1，其余为 2 | 2D half-spectrum multiplicity |
| $V$ | 参考体的三维傅里叶变换 | Fourier transform of the reference volume |
| $R$ | 将切片坐标转入参考体坐标的三维旋转 | Slice-to-volume rotation |
| $\mathcal P_R$ | 按取向取傅里叶中心切片 | Central slice operator |
| $D_n(R,s)$ | 预测与对齐观测的加权残差平方和 | Weighted residual sum of squares |
| $j$ | 搜索网格中的旋转编号 | Rotation index |
| $q$ | 平移候选编号 | Shift index |
| $v$ | 观察方向编号 | Viewing direction index |
| $a$ | 面内角采样编号 | In-plane angle index |
| $t$ | 当前颗粒的取向样本，求和跨颗粒时包含颗粒编号 | Orientation sample with implicit particle index |

## 二维分类与居中 / 2D classification and centering · Op-1

| 符号 / Symbol | 中文含义与单位 | English |
|---|---|---|
| $x$ | 待求类平均图的傅里叶系数 | Unknown class spectrum |
| $\mathcal A$ | 从笛卡尔网格插值到极坐标环并限制角向频带 | Band-limited polar sampling |
| $\mathcal A^{\ast}$ | 按实内积定义的伴随，将贡献送回网格 | Real-inner-product adjoint |
| $\Lambda$ | 法方程中的正则化项 | Regularization operator |
| $\Lambda_{kk}$ | 逐频点正则化时频点 $k$ 的权重 | Regularization weight at frequency $k$ for a diagonal penalty |
| $b$ | 含径向积分权重的极坐标数据项 | Radially weighted data term |
| $W$ | 含径向积分权重的 CTF 平方加权和 | Radially weighted sum of squared CTFs |
| $b_0$ | 前半圈数据 | First-half data |
| $b_1$ | 后半圈对应位置的数据 | Opposite-half data |
| $W_0$ | 前半圈权重 | First-half weights |
| $W_1$ | 后半圈权重 | Opposite-half weights |
| $u$ | 半圈复样本 | Half-circle complex samples |
| $E$ | 用共轭对称性补齐另一半 | Hermitian extension |
| $E^{\ast}$ | 将后半圈取共轭后加到前半圈 | Adjoint folding |
| $P$ | 全圈角向带限投影 | Full-circle angular band projection |
| $P_h$ | 半圈上的等效投影 | Equivalent half-circle projection |
| $A$ | 每整圈的角向采样点数 | Angular samples per circle |
| $L$ | 保留的最高角向谐波阶数 | Angular band limit |
| $h$ | 角向谐波阶数 | Harmonic order |
| $r$ | 极坐标环编号 | Ring index |
| $\alpha$ | 面内旋转角，rad | In-plane rotation angle |
| $c$ | 二维类别编号 | Class index |
| $p$ | 分配到某一类的颗粒姿态样本 | Particle pose sample |
| $c_p$ | 样本所属类别 | Assigned class |
| $\alpha_p$ | 样本的面内旋转角，rad | Sample rotation |
| $w_p$ | 类别与姿态样本权重（区别于噪声精度 $w_{nk}$） | Class and pose weight (not noise precision) |
| $\sigma_h$ | 将奇阶虚部恢复为复数的相位因子 | Parity-dependent phase factor |
| $\hat Y_{p,r,h}$ | 缓存的交叉项谐波，已含径向权重 | Cached weighted cross term |
| $\hat E_{p,r,2h}$ | 缓存的能量偶阶谐波 | Cached even energy harmonic |
| $\hat b_{c,r,h}$ | 旋转后按类累加的交叉项系数 | Class cross-term harmonic |
| $\hat e_{c,r,2h}$ | 旋转后按类累加的能量系数 | Class energy harmonic |
| $\bar s$ | 类坐标系中的加权平均平移，px | Mean shift in class coordinates |
| $\gamma_{\rm fb}$ | 有限差分估计的类中心反馈增益上界，无量纲 | Finite-difference feedback gain bound |
| $\bar\Sigma_{\rm within}$ | 颗粒内平移协方差的加权平均，px² | Mean within-particle shift covariance |
| $\sigma$ | 平移先验标准差，px | Shift prior standard deviation |
| $H_g$ | 居中更新的无量纲曲率矩阵 | Centering curvature matrix |
| $d$ | 限幅前的居中步长向量，px | Unclipped centering step |
| $\delta_c$ | 类平均图实际移动量，px | Applied class displacement |
| $R_{\alpha_p}$ | 样本到类坐标系的二维旋转 | In-plane rotation into class coordinates |
| $s'$ | 类中心移动后更新的搜索中心，px | Updated search center |

## 粗略居中与全局搜索 / Coarse centering and global search · Op-2, Op-3

| 符号 / Symbol | 中文含义与单位 | English |
|---|---|---|
| $T_k$ | 径向参考模板 | Radial reference |
| $\mathcal F_{\mathrm{sum}}^{-1}$ | 未除以网格点数的逆离散傅里叶变换 | Unnormalized inverse discrete Fourier transform |
| $g_0$ | 圆对称通道的径向增益 | Isotropic radial gain |
| $g_2$ | 二阶角向通道的径向增益 | Second-order radial gain |
| $\theta_k$ | 频点方位角，rad | Frequency azimuth |
| $T_{0k}$ | 调整增益后的圆对称模板 | Scaled isotropic template |
| $t_k$ | 余弦和正弦两个形状分量组成的列向量 | Two-component shape basis |
| $h_{n,0}$ | 圆对称模板相关图 | Isotropic correlation map |
| $h_{n,1}$ | 二阶余弦通道相关图 | Cosine correlation map |
| $h_{n,2}$ | 二阶正弦通道相关图 | Sine correlation map |
| $h_{n,1:2}$ | 两个形状通道的相关值组成的列向量 | Stacked shape correlations |
| $W_{nk}$ | 半谱重数、噪声精度和 CTF 平方的乘积 | Multiplicity times precision times squared CTF |
| $G_n$ | 形状基的加权内积矩阵加单位阵 | Regularized shape Gram matrix |
| $v_n(s)$ | 扣除圆形模板贡献后的形状相关向量 | Residual shape correlations |
| $z_n(s)$ | 积分消去形状系数后的平移对数分数 | Marginal shift log score |
| $P_{jk}$ | 候选取向的中心切片值 | Trial slice value |
| $E_n$ | 与姿态无关的观测能量 | Observation energy |
| $D_{njq}$ | 粗搜索中按独立半谱计算的残差平方和 | Coarse search cost |
| $D_{nj}^{\min}$ | 固定取向对全部平移取最小残差 | Best shift cost per orientation |
| $\tilde Y_{nqk}$ | 乘过 CTF 的移相观测 $C_{nk}Y_{nk}e^{i\phi_k(s_{nq})}$ | CTF-weighted shifted observation |
| $N_{\rm top}$ | 保留的取向数 | Orientation count to retain |
| $D_{njq}^{\rm lo}$ | 候选残差下界 | Lower cost bound |
| $D_{njq}^{\rm hi}$ | 候选残差上界 | Upper cost bound |
| $\tau$ | 块内各取向最优上界的第 $N_{\rm top}$ 小值 | $N_{\rm top}$-th smallest per-orientation upper bound |

## 取向抽样与随机梯度 / Sampling and gradients · Op-4, Op-5

| 符号 / Symbol | 中文含义与单位 | English |
|---|---|---|
| $s_{nqva}$ | 姿态联合对数权重，亦用于 Op-6 | Joint pose log weight |
| $z_{nva}$ | 对平移求和后的对数权重 | Marginal orientation log weight |
| $p(q\mid n,v,a)$ | 给定取向的条件平移概率 | Conditional shift probability |
| $\pi_{nt}$ | 归一化取向概率 | Orientation probability |
| $g_{nt}$ | 标准 Gumbel 随机扰动 | Standard Gumbel noise |
| $\kappa_n$ | 扰动后第 16 大对数分数 | Perturbed selection threshold |
| $h_{nt}$ | 经入选概率校正的取向权重 | Inclusion-adjusted weight |
| $m_t$ | 除以颗粒数后的样本权重 | Batch-scaled weight |
| $j$ | Op-5 支撑集推导中的三维坐标分量编号 | Coordinate index in the Op-5 support bound |
| $r$ | Op-5 保留频盘的半径，每盒周期数 | Retained disk radius in Op-5, in cycles per box |
| $U_{tk}$ | 对齐观测或其条件均值 | Aligned observation or conditional mean |
| $\bar U$ | 按条件平移概率求得的观测均值 $\mathbb E_q U_q$ | Conditional mean observation |
| $F_{tk}$ | 乘过 CTF 的预测 | CTF-modulated prediction |
| $r_{tk}$ | 预测减对齐观测 | Complex residual |
| $P^{\rm raw}_k$ | 补偿平移方差前的残差功率 | Raw residual power |
| $S_t$ | 未乘抽样权重的拟合分数 | Unweighted sample score |
| $v$ | 权重守恒式中的三维体素编号 | Voxel index in the mass identity |
| $\nu_v$ | 三维体素半谱重数：$k_x=0$ 平面为 1，其余为 2 | Voxel multiplicity |
| $d_v$ | 法方程矩阵的体素行和 | Normal matrix row sum |

## 全局后验与局部精修 / Global posterior and local refinement · Op-6, Op-7

| 符号 / Symbol | 中文含义与单位 | English |
|---|---|---|
| $j$ | 象限公式中的角度编号 | Angular index |
| $\mathcal C^{\rm e}_j$ | 偶阶余弦和 | Even-order cosine sum |
| $\mathcal C^{\rm o}_j$ | 奇阶余弦和 | Odd-order cosine sum |
| $\mathcal S^{\rm e}_j$ | 偶阶负正弦和 | Negated even-order sine sum |
| $\mathcal S^{\rm o}_j$ | 奇阶负正弦和 | Negated odd-order sine sum |
| $X_a$ | 角度 a 的未归一化相关值，象限式中写作 $X_j$ | Unnormalized angular correlation |
| $E_{nva}$ | 经过 CTF 调制的模板能量 | Modulated template energy |
| $T$ | 正的温度参数 | Positive temperature |
| $\ell_{nq}$ | 平移对数先验 | Log shift prior |
| $R_n$ | 当前取向 | Current orientation |
| $Q_j$ | 局部试探旋转 | Local trial rotation |
| $\mathcal I_V$ | 三维频域插值 | Fourier volume interpolation |
| $S_{njk}$ | 局部候选的切片值 | Local slice sample |
| $D_{njq}$ | 局部搜索的加权残差平方和 | Local weighted residual sum of squares |
| $\chi$ | 基准位置的复相关量 | Complex correlation at the base shift |
| $\psi$ | 偏移引入的相位，rad | Offset phase |
| $S_k$ | 固定姿态的切片值 | Fixed slice value |
| $U_k$ | 固定平移后的对齐观测 | Aligned observation |
| $\Delta$ | 两个主轴共同的欠焦增量，Å | Common defocus increment |
| $\lambda$ | 电子波长，Å | Electron wavelength |
| $x_k$ | 欠焦引起的相位增量，rad | Phase increment |
| $c_{0k}$ | 基准 CTF | Baseline CTF |
| $c_{1k}$ | 基准相位增加四分之一周期后的 CTF | Quadrature CTF |
| $C_k(\Delta)$ | 更新后的 CTF | Updated CTF |

## 反投影 / Backprojection · Op-8

| 符号 / Symbol | 中文含义与单位 | English |
|---|---|---|
| $p_{tq}$ | 取向和平移的联合后验概率 | Joint posterior probability |
| $M_{tk}$ | 后验加权复相位和 | Posterior-weighted phase sum |
| $\rho_t$ | 取向的边缘概率 | Marginal orientation probability |
| $j$ | 对称偏移的配对编号 | Offset pair index |
| $\delta_j$ | 每对选定的正向偏移向量，px | Representative offset |
| $p_{t0}$ | 中心点联合概率 | Center probability |
| $p_{tj}^+$ | 正向偏移联合概率 | Positive-offset probability |
| $p_{tj}^-$ | 反向偏移联合概率 | Negative-offset probability |

## 数学记号与实验量 / Mathematical notation and benchmarks

| 符号 / Symbol | 中文含义与单位 | English |
|---|---|---|
| $i$ | 虚数单位 | Imaginary unit |
| $\pi$ | 圆周率 | Circle constant |
| $e$ | 自然对数的底 | Euler’s number |
| $\exp$ | 自然指数函数 | Natural exponential |
| $\log$ | 自然对数 | Natural logarithm |
| $\cos$ | 余弦 | Cosine |
| $\sin$ | 正弦 | Sine |
| $\bar z$ | 复共轭，协方差上方的横线表示平均 | Complex conjugate or mean for covariance |
| $\Re$ | 实部 | Real part |
| $\Im$ | 虚部 | Imaginary part |
| $\lvert z\rvert$ | 复数的模或实数绝对值 | Magnitude |
| $z^\top$ | 转置 | Transpose |
| $z^*$ | 伴随 | Adjoint |
| $G_n^{-1}$ | 逆矩阵 | Matrix inverse |
| $\hat z$ | 角向傅里叶系数 | Angular Fourier coefficient |
| $\mathrm{diag}$ | 构造对角矩阵 | Diagonal matrix |
| $I_2$ | 二阶单位阵 | Two-dimensional identity |
| $\mathbf1$ | 条件成立取 1，否则取 0 | Indicator |
| $\mathbb E_q$ | 按条件平移概率求期望 | Conditional expectation over shifts |
| $\sum$ | 按下标求和 | Summation |
| $\min$ | 最小值 | Minimum |
| $K$ | 二维分类中的类别数 | Number of classes |
| $K$ | Top-K 中保留的候选数 | Retained candidate count |
| $M$ | 旋转库大小 | Rotation bank size |
| $Q$ | 平移候选数，4Q 在角度合成对照中指四象限 | Number of shifts, except 4Q for four quadrants |
| $r$ | 频带截断半径，每盒周期数 | Frequency cutoff |
| $e_2$ | 差值二范数与非零参考二范数之比 | Relative L2 error |
| $S^2$ | 观察方向单位球面 | Unit sphere |
| $C_1$ | 仅有恒等旋转的点群 | Trivial rotation group |
| $D_2$ | 含四个旋转的二面体点群 | Dihedral rotation group of order four |
| $S_{\rm mean}$ | 以 Phase 1 平均平移为中心的混合平移先验 | Mixture shift prior centered on the Phase 1 mean |
| $\mathrm{FSC}_{\mathrm{true},0.143}$ | 掩膜效应校正后的半图傅里叶壳相关降至 0.143 时的分辨率，Å | Corrected half-map FSC resolution |
| $\mathrm{FSC}_{0.5}$（地图—模型） | 地图与原子模型 FSC 降至 0.5 时的分辨率，Å | Map-to-model FSC resolution at 0.5 |
| $B_{\rm G}$ | Guinier 拟合的 B 因子，Å² | Guinier B factor |
| $\sigma$（6.2 节） | 估计平移相对真实扰动的误差标准差，px【待核】 | Shift error standard deviation [TO VERIFY] |
| $\mathrm{LSE}$ | 指数和的自然对数 | Log-sum-exp |
| $\mathrm{MC95}$ | 蒙特卡洛重复实验的 95% 区间 | Monte Carlo 95% interval |
