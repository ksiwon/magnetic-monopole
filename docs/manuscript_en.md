# What would a true magnetic charge leave behind?

*Research draft, 16 December 2026. Analytical and numerical work assisted by language models. No experiment or external review has taken place.*

## Abstract

A Dirac pole crossing an ideal superconducting turn changes the persistent current by $h/(eL)$ in magnitude. Opposite charges crossing the same aperture in the same direction cancel in the final reading. The possibility of measuring them separately depends on their supply, survival, transport and detector acceptance. We obtain a coherent circular inspiral time and exhibit a trajectory for which a bound on the initial radius fails as a bound on the present binding energy. A radiation-era capture calculation gives very few incident pairs for the specified dilute initial conditions. An orbit-averaged diffusion problem admits an analytic survival function. Converting that function to an energy scale requires channel-resolved scattering information. Neither the relic population nor a geological inventory is established. We examine timing cuts for decelerating tracks and the sensitivity of solar catalysis bounds to loss of captured charges. We report no new exclusion.

## 1. Observables and scope

[Calculation] We use $\nabla\cdot\mathbf B=\mu_0\rho_m$ in SI, $g_D=h/(\mu_0e)$, $K=\mu_0g^2/(4\pi)$, pole mass m and reduced mass $\mu=m/2$. Flux F is in cm⁻² s⁻¹ sr⁻¹ and counts incident objects. One-sided isotropic incidence on a plane gives $\pi FAT$. An emergent source of H in spin ice or of an effective Berry field has zero physical closed-surface B flux. We consider a real unscreened magnetic charge. A string-confined state with no external flux requires a different calculation.

[Sources] Dicus and Teplitz [1] relate field disruption to a lifetime and discuss separation during flight. Blanco-Pillado and Olum [2] treat plasma friction and radiative formation. The comparison below uses the text of both papers. The origin of the field-disruption idea and the uniqueness of the present calculations are outside our claims.

## 2. Classical disruption and radiation

[Calculation] For an isolated nonrelativistic pair, $H=p^2/(2\mu)-K/r-gBz$. In units of the zero-field semi-major axis a and $\sqrt{\mu a^3/K}$, the field is $b=gBa^2/K$. The saddle energy alone gives $1/16$. Holding the parabolic actions fixed up to the separatrix gives classical thresholds 0.12978–0.38341, with 0.16744–0.20810 for initially circular orbits. In parabolic coordinates $\xi=r+z,\eta=r-z$, the escape branch satisfies

$$p_\xi^2=E/2+\beta_1/\xi-L_z^2/(4\xi^2)+b\xi/4.$$

The other branch reverses the field term and replaces $\beta_1$ by $1-\beta_1$. A double root of $\xi^2 p_\xi^2$ closes the escape barrier. For fixed unit axial angular momentum the effective potential in cylindrical radius s is $1/(2s^2)-1/r-bz$. Stationarity gives $s^4=r^3$. Maximizing $b=y^4\sqrt{1-y}$ with $y=r^{-1/2}$ yields $b_c=2^{12}/3^9$. A numerical zero of the gradient and Hessian determinant gives 0.20809836.

[Calculation] In the stored 4096-orbit circular ensembles at b=0.18, the escape fractions for a 200-period ramp and abrupt switching are 0.743 and 0.625. The adiabatic prediction is 0.742. At b=0.17 the gradual result is 0.391 versus 0.372. A WKB exponent of 30 at $n=10^5$ corresponds to fractional offsets up to 0.0034 for the four states sampled. This criterion depends on exposure. For weak steady fields the first-order eccentricity is $|\sin\theta\sin(1.5b\omega t)|$ for an initially circular orbit inclined by θ in angular momentum. Secular calculations give at least tenfold lifetime reduction for about 45% of isotropic directions when many coherent Stark cycles precede collapse and apsidal precession is slow. The direct comparison covers five inclinations and a finite shrinkage interval (Korean report §§5–8, 18).

[Calculation] For wavelengths long compared with the orbit, the two far-field amplitudes add as $g\ddot{\mathbf r}$. Integrating the transverse pattern and then the energy balance gives

$$P=\frac{2K^3}{3\mu^2 c^3 a^4},\qquad \tau(a)=\frac{\mu^2 c^3 a^3}{4K^2}.$$

At fixed circular radius the power is twice the sum of two separate Larmor powers. In Gaussian natural units the lifetime is $n^6/(2m\alpha_m^5)$, with $\alpha_m=g^2$. Equations (1)–(4) of [1] already imply the $m^2 B^{-3/2}$ scaling. Their approximate lifetime and Eq. (6) of [2] are twice the coherent result at the corresponding orbit. The core evolution lies beyond this approximation.

For 50 μT, the aligned adiabatic branch extends to a zero-field radius of 1.17035 μm. Imposing this cap **at the start** and using the vacuum lifetime yields mass scales of $1.394\times10^8$ and $2.440\times10^8$ GeV over 4.5 and 13.8 Gyr. Applying a field only on arrival changes the problem. In vacuum $\tau(a_i)-\tau(a_f)=t$. For $m=10^8$ GeV an initial 2.147 μm shrinks to 0.702 μm after 13.8 Gyr, leaving 0.501 Gyr of circular lifetime. Direct integration agrees. This example tests the inference about age. It assumes no earlier destructive environment.

## 3. How many pairs could form?

[Calculation] For a near-parabolic encounter, integration of dipole power gives $\Delta E=\pi K^{5/2}/(2\sqrt2\mu^{3/2}c^3r_p^{5/2})$. At $\Delta E=\mu v^2/2$ the capture area is $\pi(r_p^2+2Kr_p/(\mu v^2))$. An exact hyperbolic trajectory integral agrees within 0.03% at $\beta=10^{-4}$ and $10^{-3}$. For $10^{10}$ GeV, relative and characteristic speeds $10^{-3}c$, and the illustrative combined free flux $8\times10^{-16}$, the homogeneous formation rate is $3.35\times10^{-71}$ cm⁻³ s⁻¹. Retaining every pair for 10 Gyr gives an equivalent flux of $2.52\times10^{-47}$. At the boundary the emitted energy is only 0.078 of the characteristic photon energy. The continuous-loss capture criterion has a serious quantum uncertainty.

[Calculation, sources] In natural units let Y be the initial free abundance **per sign** divided by entropy density s, and Z the corresponding pair yield. Use

$$\dot Z=s C(\alpha_m/m)^2(m/T_M)^{0.9}(Y-Z)^2.$$

Equation (17) of [2] gives C=2.483. Averaging the focused parabolic cross section over Maxwell relative speeds gives 16.69 by quadrature and a gamma integral. We leave the normalization discrepancy unresolved. Substitution of the stated 1 MeV and $10^{11}$ GeV into their Eq. (23) gives a coefficient $7.52\times10^{10}$ multiplying the squared yield. We cannot reproduce $4\times10^6$ in Eq. (24) at that mass.

We use C=2.483, $T_i=50$ keV, $T_f=0.8$ eV, $T_M=T_i(T/T_i)^p$, $g_{*s}=3.91$, $g_*=3.36$, radiation domination, zero initial pairs and no destruction. With $J=\int_{T_f}^{T_i}s\langle\sigma v\rangle dT/(HT)$, the solution $Z=Y^2J/(1+YJ)$ agrees with numerical integration in cosmic time. Take $Y=10^{-26}$, present entropy density 3000 cm⁻³, local pair enhancement $2\times10^5$ and speed $10^{-3}c$.

| Pole mass (GeV) | Cooling p | Pair yield | Local pair F | Arrivals per km² in 10 yr |
|---:|---:|---:|---:|---:|
| 10⁹ | 1 | 6.27×10⁻⁴⁰ | 8.97×10⁻²⁵ | 8.89×10⁻⁶ |
| 10⁹ | 2 | 8.04×10⁻³⁷ | 1.15×10⁻²¹ | 0.0114 |
| 10¹⁰ | 1 | 4.98×10⁻⁴¹ | 7.12×10⁻²⁶ | 7.06×10⁻⁷ |
| 10¹⁰ | 2 | 6.39×10⁻³⁸ | 9.14×10⁻²³ | 9.07×10⁻⁴ |

[Inference] For thermal coupling (p=1) and free cooling (p=2), the yields differ by three orders of magnitude. Identical enhancement for free charges implies $1.43\times10^{-11}$ per sign, incompatible with the slow free-pole limit under that velocity assumption. Galactic acceleration could change the comparison. Neither scenario determines the actual abundance. Direct formation, initial correlations, plasma and orbital history, and later structure formation remain open.

## 4. Energy transfer and break-up

[Sources] We obtained only the abstract of Derkaoui et al. [3]. Figure 2(a) of [4] shows high-density silicon with an interpolated region. A visual reading near $\beta=10^{-3}$ gives approximately 0.035 GeV cm²/g, with roughly 30% reading uncertainty and unknown transfer to insulators. In the He model of [5], straight-line impulses and central scattering give transport cross sections of 0.00638 and 0.00655 Å² at $\beta=2\times10^{-4}$. The model supplies no SiO₂ elastic fraction.

[Calculation] For independent collisions with a stationary free target M, $q^2=2M T$ gives $D_p=2MVf_{\rm el}$ for the trace of momentum covariance per time. Correlation χ of increments on the two poles gives relative diffusion $(1-\chi)D_p/2$. Internal excitation, moving targets, lattice modes and irreversible capture require separate kernels. At 20 nm isotropic separation the projected spacing falls below 0.1 nm only about $1.25\times10^{-5}$ of the time. This supports independent local impacts for wide orbits without bounding collective correlations.

For $u=\ln(V_0/V)$, positive binding energy E, constant longitudinal velocity weight C and stopping force f, define

$$G=(V_0/V)^{2(1-C)}(f_0/f)^{2C},\quad H=\sum_j(1-\chi_j)M_j V^2 f_{{\rm el},j}/f,\quad I=\int H\,du/G.$$

Linear drag alone gives $a/a_i=(V/V_0)^2$. The mean drift solution is $G(E_i-I)$. In the isotropic white-noise orbit average, $X=E/G$ obeys $dX=-dI+\sqrt{4X/3}\,dW_I$. Absorption at zero gives survival $P(5/2,3E_i/(2I))$ with P the regularized lower incomplete gamma function. For initial $E_i/I$ ratios 0.2, 0.5, 1 and 3 the predictions are 0.0120, 0.0869, 0.3000 and 0.8909. The 512-step simulation with 30,000 paths gives 0.0113, 0.0884, 0.3001 and 0.8912. Orbit averaging fails near a separatrix and anisotropic scattering can change this result.

At fixed total stopping, assigning an added channel to independent elastic recoil or to a limiting low-recoil excitation changes I from 6380 to 160 eV in our Si example (report §10.4). The input law in GeV cm²/g is $S=S_n+27\beta+2300\beta/[1+(\beta/0.000214)^3]$, with $S_n$ the screened nuclear impulse term. We integrate from $\beta=10^{-3}$ to $10^{-6}$ with longitudinal weight 1/3 and a 28 u target. These are sensitivity tests. No universal threshold follows. For a reaction target fraction of 1%, 28 u, 2700 kg/m³ and 260 m, a mean capture cross section of $6.62\times10^{-26}$ cm² gives unit optical depth. Nuclear binding calculations [6] do not give this cross section or the migration barrier. The fate and visible annihilation yield of a compact pair remain uncertain.

[Calculation] A necessary timescale test precedes averaging. With the full elastic test channel, density 2700 kg/m³, $\beta=10^{-3}$, $10^{10}$ GeV and 3 eV binding, $t_h=mE_i/(MVf_{\rm el})=0.605$ μs versus a 21.56 μs orbital period. Only 0.0281 orbits elapse in one heating time. Holding position fixed in this fast limit, velocity in units of initial circular speed diffuses inside a ball of radius $\sqrt2$, with diffusivity 1/6 in units of $t_h$. The radial heat equation gives survival 0.6974 at $t_h/3$ versus 0.8909 in the orbit average. At $t_h$ it gives 0.3310, verified by finite differences. Integrating 24,000 moving Coulomb orbits with 512 steps and a local Brownian bridge correction gives 0.3295. Restricting impulses to the transverse plane gives 0.3723 and 0.3153 for initial relative velocity parallel and perpendicular to flight, compared with fixed-position disk solutions 0.3768 and 0.3187. These short tests omit fields and drag. First crossing of zero binding need not imply permanent separation.

## 5. Transport, storage and charge balance

[Calculation] The field-parallel range is $R_\pm=m\int V\,dV/(f\mp gB)$. For $10^{10}$ GeV and 50 μT, a test law with nuclear, atomic and electronic stopping gives a 3.15 cm range difference for separation at $\beta=10^{-3}$ and 0.447 mm at $3\times10^{-4}$, both truncated at $10^{-6}$. Omitting the added atomic term from the start gives 1.65 m. Trapping and transverse motion are additional problems. A single-site escape model at 300 K and $10^{13}$ attempts/s needs 1.76 eV for one expected hop in a billion years. Biased hopping over 0.3 nm under a constant 50 μT gives mean displacements of 2.99 m and 1.30 mm at barriers of 1.0 and 1.2 eV respectively.

For steady exhumation at speed w, fixed range R, density ρ and joint retention L, the surface inventory per mass is $\pi F_{\rm pair}\int_0^{\min(R,wT)}2zL(z)\,dz/(\rho w R^2)$. Taking a hypothetical pair intensity $8\times10^{-16}$, R=260 m, 10 m/Myr and 100 Myr of exposure yields 0.0294 pairs/kg at complete retention and $8.69\times10^{-5}$ pairs/kg for a 1 Myr exponential loss time. The measured samples [7,8] constrain net charge. Their aperture sizes alone cannot determine the efficiency for splitting pairs.

[Inference] Identical isotropic pinning thresholds $f_p$ and no other forces imply $K/d^2\le f_p$ and sufficient release at $B>2f_p/g$. Release does not ensure collection. A real candidate requires independent readout, repeated bidirectional scans, blank and pseudo-pole controls, and separate significance for each opposite charge before a balance test.

## 6. Two tests using published search information

[Sources, calculation] NOvA [9] reports $6.6\times10^{-16}$ at $\beta=10^{-3}$ in the $m>10^9$ GeV column. Its $8\times10^{-16}$ summarizes a speed interval. With zero candidates, the equivalent exposure is $3.49\times10^{15}$ cm² s sr. A pair-to-single exposure ratio r gives a conditional limit $6.6\times10^{-16}/r$ for identical incident phase space. At r=0 no limit follows. Detector-level injection is needed.

For mass stopping $S=k\beta$, velocity is linear in column. At uniform hit positions x on a unit track losing fraction d of entry speed, time is proportional to $-\ln(1-dx)$. Exact moments and regression over 10,000 positions reach the published squared-correlation cut 0.95 at d=0.84291. For incident $\beta=10^{-3}$, assumed columns 1330 and 1000 g/cm² with k=27 and 12 GeV cm²/g, the ideal timing condition and a 10 m path require about $5.01\times10^7$ GeV. Requiring exit speed at least 0.0006c raises this to $1.20\times10^8$ GeV. Light yield, angular coverage, gaps and trigger logic prevent extending the experimental bound from these tests.

[Sources, calculation] For solar proton-decay catalysis [10], the Eq. (6) inputs give $5.29\times10^{11}$ decays/s per pole at $\sigma_0=1$ mb and $\sigma=\sigma_0/\beta_{\rm rel}^2$. The text states $1.7\times10^6$. The neutrino intensity limit 166.6 cm⁻² s⁻¹ gives $7.42\times10^{17}$ poles using the former rate, close to the published $7.1\times10^{17}$. Their slow-limit flux coefficient is $6.3\times10^{-24}$ for the stated branching and capture assumptions, approximately below $10^{17}$ GeV and $\beta<10^{-3}$.

Adding loss $\dot N=C-AN^2$ gives $N=\sqrt{C/A}\tanh(t\sqrt{CA})$. With $\lambda=AN_*t_\odot$ at limiting population $N_*$, the required influx multiplier is 1.44 at λ=1 and approximately λ at λ≥10. Numerical integration confirms the scaling. A negligible catalytic branch or strong losses remove the apparent sensitivity. These calculations use the published equations and aggregate results. No event selection was re-run.

## 7. Interpretation and reproducibility

[Inference] The specified radiative capture scenarios provide little motivation for a dedicated pair experiment. A general exclusion would require an initial distribution, differential transport data, retention and detector response. The comparisons in the Korean report §12.1 include ancient mica, meteorites, lunar material, polar ice [11], magnetometry and sample subdivision. Magnetic current adds a work term to energy conservation. It supplies no energy on its own.

Scripts 15–18 and 20, their JSON outputs and the repository README specify the checks. Historical calculations 02–04 provide the stored orbit ensembles. Source access and locations are documented in `refs/M_primary_ko.md`.

## Sources

1. Dicus & Teplitz, Nature 303, 408–409 (1983), [original](https://doi.org/10.1038/303408a0).
2. Blanco-Pillado & Olum, [astro-ph/9904315](https://arxiv.org/abs/astro-ph/9904315), §III.
3. Derkaoui et al., [Astroparticle Physics 9, 173 (1998)](https://doi.org/10.1016/S0927-6505(98)00016-4), abstract only.
4. Patrizii & Spurio, [1510.07125](https://arxiv.org/abs/1510.07125), review.
5. Bracci, Fiorentini & Tripiccione, IFUP TH-83/26, p. 17.
6. Gamberg et al., [hep-ph/9906526](https://arxiv.org/abs/hep-ph/9906526), Table I.
7. Jeon & Longo, [hep-ex/9508003](https://arxiv.org/abs/hep-ex/9508003).
8. Bendtz et al., [1301.6530](https://arxiv.org/abs/1301.6530).
9. NOvA, [2608.03888](https://arxiv.org/abs/2608.03888), preprint, Table I and §§II–VI. See also [2009.04867](https://arxiv.org/abs/2009.04867).
10. Super-Kamiokande, [1203.0940](https://arxiv.org/abs/1203.0940), Eqs. (6)–(9).
11. [2409.04552](https://arxiv.org/abs/2409.04552), Fig. 7, projected sensitivity.
