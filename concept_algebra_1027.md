
# Concept algebra from G: working math (10-27, notation revised 10-30)

Discussion notes, not a spec.
- **Assumption:** G is at optimum on π's support, $\kappa^{\mathbb Q}_S=\kappa_S$ for $S\in\operatorname{supp}\pi$ (see **Laws** in §0), unless a statement says otherwise. Everything else is labeled as a claim, a conjecture or an exercise.
- **Code conventions:**
  - `flow.py` uses $t=1$ for noise.
  - Slot $j$ of the condition window holds lag $L-1-j$.
  - The masking regimes come from `ConditionSampler` in `ldm/data.py`.

## 0. Setup and notation

D18 locked the condition window to GPT-2's context ($W=L=256$). Everything is indexed by **lag from the current token**, so all positions share one lattice.

| Object | Symbol | Notes |
|---|---|---|
| Current-token position | $n\in[32,L-1]$ | Code: `pos`. GPT-2 reads exactly $x_{0:n}$ |
| Lag | $k\in\Lambda=\{0,\dots,L-1\}$ | Token $x_{n-k}$, which sits in slot $L-1-k$ |
| Absent token | $x_{n-k}:=\bot$ for $k>n$ | A constant, masked out of attention. It carries no information |
| Context lags | $\Lambda^+=\Lambda\setminus\{0\}$ | The ground set for all lattice work |
| Base σ-algebra | $\mathcal F_0=\sigma(n,x_n)$ | Part of every trained non-null condition |
| Lattice | $\mathcal F_S=\mathcal F_0\vee\sigma(x_{n-S})$, $S\subseteq\Lambda^+$ | **One fixed lattice $2^{\Lambda^+}$ for all $n$** |
| Null | $\mathcal F_\bot=\{\emptyset,\Omega\}$ | Drops $n$ and $x_n$. A CFG device, **outside** the lattice |
| Latent at flow time $t$ | $Z_t=(1-t)Z+t\varepsilon$ | Scott's $\{Z_0,\dots,Z_1\}$; $Z\equiv Z_0$ |
| Block $\ell$ | $Z^{(\ell)}\in\mathbb R^{128}$, $\ell\in\{0..11\}$; $Z^{(D)}$ for $D\subseteq\{0..11\}$ | |
| Laws | $\mathbb P$ (data), $\mathbb Q$ (G's kernels), $\mathbb P\otimes\kappa^{\mathbb Q}$ (hybrid) | See **Laws** below |
| Kernel | $\kappa_S=\mathbb P(Z\in\cdot\mid\mathcal F_S)$ | G learns $\kappa^{\mathbb Q}_S$ |
| Velocity | $v_S(z,t)=\mathbb E[\varepsilon-Z\mid Z_t=z,\mathcal F_S]$ | |
| Denoisers | $\hat\varepsilon_S$, $\hat Z_S$ | |
| Score | $s_S$ | |
| Masking law | $\pi$ on $\{\bot\}\cup2^{\Lambda^+}$ | |
| Brownian motion | $B_t$ | |
| Möbius transform | $\mu_h$ | |

**Laws.**
- **$\mathbb P$, the data law.** A joint law on $(x_{0:L-1},n,Z)$, built in three steps:
  1. $x_{0:L-1}$ is a packed 256-token WikiText-103 train sequence, drawn uniformly.
  2. $n\sim\mathrm U[32,L-1]$. The pipeline takes 16 positions per sequence without replacement; each is uniform on its own.
  3. $Z=\mu_{\text{VAE}}(\text{GPT2}(x_{0:n}))$. That is frozen GPT-2 traces rounded to fp16, passed through the frozen rev7B encoder mean (`z_source=mu`).
  - $\mathbb P$ is a push-forward of the token law. Given the tokens, $Z$ is a Dirac mass, so all randomness in $\kappa_S$ is randomness in the unseen tokens under WikiText's joint law.
  - "Data" means *GPT-2 seen through this VAE*: a different VAE checkpoint gives a different $\mathbb P$.
  - In practice $\mathbb P$ is an empirical measure over finitely many sequences.
  - $\mathbb P$ involves no masking.
- **$\mathbb Q$, G's model.** A **family of kernels, not a joint law.** G never models tokens.
  - For each condition $c$, meaning $(n,x_n,x_{n-S})$ or $\bot$, define $\kappa^{\mathbb Q}_S(\cdot\mid c)$ as the push-forward of $\mathcal N(0,I)$ through a named sampler driven by $v^\theta_S$.
  - Examples of named samplers: "Euler ODE, 50 steps" (the default), or "the $g_*$ SDE" from §1.
  - **The sampler is part of $\mathbb Q$.** With an imperfect $v^\theta$, different samplers give different endpoint laws; they agree only at optimum. Results must name it.
- **Hybrid law.** Every joint quantity below pairs contexts drawn from $\mathbb P$ with latents drawn from G: $\mathbb P(dc)\,\kappa^{\mathbb Q}_S(dZ\mid c)$. This covers:
  - the variances over contexts in $d_h$;
  - the expectations over $x_{n-S}$ in $\iota$;
  - the mixtures in the tower test.
  - The tower test adds a third law, MDLM's token law, to fill the unseen lags.
- **Optimality, precisely.** "G at optimum" means $\kappa^{\mathbb Q}_S=\kappa_S$ for $\mathbb P$-a.e. context and every $S\in\operatorname{supp}\pi$. Outside π's support, $\mathbb Q$ is extrapolation and nothing ties it to $\mathbb P$. This is one more reason for `spans`: it puts the lattice to be analysed inside π's support.

**Facts that follow:**
- **Top element.** $Z$ is a deterministic function of $x_{0:n}$, so $\mathcal F_{\Lambda^+}$ determines $Z$ and $\kappa_{\Lambda^+}=\delta_Z$. KLs against it are infinite.
- **Absent lags drop out.** For lags $k>n$, $\mathcal F_S=\mathcal F_{S\cap[1,n]}$. Absent lags contribute nothing to any Möbius term, so they need no special cases.
- **Bottom of the trained lattice.** $\mathcal F_\varnothing=\mathcal F_0$ is the $m=0$ suffix (current token only). It is in π's support, at about 11% of draws.
- **What π contains (default, naive):**
  - null $\bot$;
  - suffix chains $S_m=\{1,\dots,m\}$, with $m$-bins tied to $W$ by D18;
  - "holes", i.e. random $S$.
  - The `spans` regime (off by default) partitions $\Lambda$ into $k$ contiguous lag blocks and puts mass on all $2^k$ unions. Restricted to $\Lambda^+$, the blocks are $\Lambda^+_1,\dots,\Lambda^+_k$; the code's first block also holds lag 0, which is always visible anyway.

**Why injectivity doesn't collapse the theory (your weakness 2).**
- $Z$ is (near) injective in $x_{0:n}$, but not in $(n,x_n,x_{n-S})$ for $S\subsetneq\Lambda^+\cap[1,n]$.
- Unseen tokens carry real randomness under the joint token law.
- G learns that law, because the encoder is MDLM block 0 and masking is marginalization.
- So $\kappa_S$ is non-degenerate everywhere below the top.

## 1. RF already is a diffusion model (your weakness 1)

**Accessors** (as in `flow.py`):
$$\hat\varepsilon_S=z+(1-t)v_S,\qquad \hat Z_S=z-t\,v_S,\qquad s_S(z,t)=\nabla_z\log p_t(z\mid\mathcal F_S)=-\frac{\hat\varepsilon_S}{t}=-\frac{z+(1-t)v_S}{t}.$$

**Family of samplers with the same marginals.** For any $g(t)\ge0$, the reverse SDE run from $t=1$ to $0$ keeps the marginals $p_t(\cdot\mid\mathcal F_S)$:
$$dZ_t=\big[v_S-\tfrac{g^2}{2}s_S\big]dt+g\,d\bar B_t$$
`em_sample` is this SDE with constant $g$ (`churn`). Write $\mathcal P_S$ for its path law on $C([0,1],\mathbb R^{12\times128})$.

**Girsanov.**
- Take two conditions $S,S'$ (or $\bot$) with the same $g$ and the same $\mathcal N(0,I)$ start.
- From $\Delta s=-\frac{1-t}{t}\Delta v$, the drift difference is $\Delta b=\Delta v\,\big(1+\tfrac{g^2(1-t)}{2t}\big)$.
- So:
$$\mathrm{KL}(\mathcal P_S\|\mathcal P_{S'})=\tfrac12\int_0^1\frac{\big(1+\frac{g^2(1-t)}{2t}\big)^2}{g^2}\,\mathbb E_{p^S_t}\|v_S-v_{S'}\|^2\,dt.$$
- Minimizing pointwise over $g$ gives $g_*^2=\frac{2t}{1-t}$, and then:
$$\boxed{\mathrm{KL}_*(S\|S')=\int_0^1\frac{1-t}{t}\,\mathbb E_{z\sim p^S_t}\|v_S(z,t)-v_{S'}(z,t)\|^2\,dt}$$

**Claim: $g_*$ is the canonical forward SDE.**
- The RF interpolant $\alpha_t=1-t$, $\sigma_t=t$ is the marginal of the forward SDE with $f=\frac{d\log\alpha}{dt}=-\frac1{1-t}$.
- Its diffusion is $g^2=\frac{d\sigma^2}{dt}-2f\sigma^2=\frac{2t}{1-t}$, which is exactly $g_*$.
- That forward process does not depend on the condition. So the $g_*$ path law is $\kappa_S\otimes(\text{one fixed bridge})$, and the path KL equals the endpoint KL:
$$\mathrm{KL}(\kappa_S\|\kappa_{S'})=\mathrm{KL}_*(S\|S')\quad\text{(at optimum)}.$$
- For any other $g$ it is only an upper bound, by data processing.
- **Exercise:** check this. Also check the equivalent forms $\int\frac{\|\Delta\hat\varepsilon\|^2}{t(1-t)}dt$ and $\int\frac{1-t}{t^3}\|\Delta\hat Z\|^2dt$.

**Practical upshot.**
- **No retraining is needed** for a canonical diffusion. "Canonical" is a *sampler* choice, $g_*(t)$, and it only takes a non-constant $g$ in `em_sample`.
- **The training objective only changes weighting** (Kingma & Gao). It moves where along $t$ the error sits $(\mathbb Q\ne\mathbb P)$, not the target.
- **Where the KL weight sits:** it is $\frac{1-t}{t}$, so it emphasizes small $t$, where logit-normal(0,1) puts little mass. If anything changes, change $p(t)$ or importance-weight the estimator, not the parameterization.
- **Don't use *Reflow*** (iterated rectification). It replaces the independent coupling of $(\varepsilon,Z)$ and loses the posterior structure that §2–§5 rely on. The code uses plain 1-RF.

## 2. Information from G (I-MMSE)

- **Gaussian channel.** With $\gamma=\frac{(1-t)^2}{t^2}$ and $Y=Z_t/t=\sqrt\gamma\,Z+\varepsilon$, I-MMSE gives $\frac{d}{d\gamma}I=\frac12\mathrm{mmse}(\gamma)$. This holds conditionally on $\mathcal F_0$ throughout.
- **Pythagoras.** $\hat Z_\varnothing$ is a coarser conditional expectation than $\hat Z_S$, so $\mathrm{mmse}_\varnothing-\mathrm{mmse}_S=\mathbb E\|\hat Z_S-\hat Z_\varnothing\|^2$.
- **Context information**, i.e. what the lags in $S$ add beyond the current token:
$$\iota(S):=I(Z;x_{n-S}\mid\mathcal F_0)=\int_0^1\frac{1-t}{t}\,\mathbb E\|v_S-v_\varnothing\|^2\,dt=\sum_{\ell=0}^{11}\int_0^1\underbrace{\frac{1-t}{t}\,\mathbb E\|v^{(\ell)}_S-v^{(\ell)}_\varnothing\|^2}_{i^{(\ell)}_S(t)}\,dt.$$
- **Base information**, with the same formula using $v_\varnothing$ against $v_\bot$:
$$\iota_0:=I(Z;n,x_n).$$
  - The chain rule gives $I(Z;n,x_n,x_{n-S})=\iota_0+\iota(S)$.
  - $\iota_0$ is reported, but it is not part of the lattice.
- **The density $i^{(\ell)}_S(t)$** is nats about $Z$, attributable to $x_{n-S}$, resolved at noise $t$ in block $\ell$.
  - It decomposes along time and depth **without a filtration**.
  - It is **not** $I(Z^{(\ell)};x_{n-S}\mid\mathcal F_0)$. A per-coordinate MMSE split is an attribution, not a chain rule.
- **Pointwise versions** per context follow Kong et al. (2023/2024).

## 3. The input lattice and consistency

- **Lattice operations** on $2^{\Lambda^+}$:
  - $S\mapsto\mathcal F_S$ is monotone.
  - Join: $\mathcal F_S\vee\mathcal F_{S'}=\mathcal F_{S\cup S'}$.
  - Meet: $\mathcal F_S\cap\mathcal F_{S'}=\mathcal F_{S\cap S'}$, modulo null sets, given full conditional support. Softmax token laws have it.
- **Projectivity (tower property).** For $S\subseteq S'$:
$$\kappa_S=\sum_{x_{n-(S'\setminus S)}}\mathbb P\big(x_{n-(S'\setminus S)}\mid\mathcal F_S\big)\,\kappa_{S'}.$$
  - At optimum this is automatic, so Φ in §4 is monotone for free.
  - For a learned G, the **projectivity defect** is a fidelity diagnostic.
  - **Test** (sample level):
    1. Fill the unseen lags with `MDLMFull` (`ldm/prefix_block.py`).
    2. Sample $\mathbb Q$ under $S'$.
    3. Compare the mixture with $\mathbb Q$ under $S$, using FD/KID from `ldm/metrics.py`.
  - **Caveat:** MDLM's token law (OWT) is not WikiText.
- **Lattice coverage is a design lever.** Möbius inversion over a ground set $U$ needs all $2^{|U|}$ conditions well trained.
  - Lags: $U\subseteq\Lambda^+$.
  - Blocks: $U=\{\Lambda^+_1,\dots,\Lambda^+_k\}$, which is what `spans` trains.
  - The suffix chain $S_1\subset S_2\subset\cdots$ is already in π. The cheapest first object is $m\mapsto\iota(S_m)$, the information gained per added lag.

## 4. The map Φ: latent concepts carried by lag sets

- **Exact version:**
$$\Phi(S):=\sigma(Z)\cap\overline{\mathcal F_S}=\{E\in\sigma(Z):\ \mathbb P(Z\in E\mid\mathcal F_S)\in\{0,1\}\ \text{a.s.}\}.$$
  - It is a σ-algebra and monotone in $S$.
  - $\Phi(\varnothing)$ holds the events that the current token and position already settle.
  - $\Phi(S)\vee\Phi(S')\subseteq\Phi(S\cup S')$. **A strict inclusion means synergy:** a latent event that only the two lag sets decide together.
  - It is too brittle for continuous laws, so use the soft version below.

**Soft version: the determination game.**
- Take any latent statistic $h$:
  - an event indicator;
  - a linear probe on $Z$ or $Z^{(\ell)}$;
  - a decoded logit;
  - a cluster label;
  - an **SAE feature on the decoded residual stream**.
- Define the closed Sobol index relative to the base:
$$d_h(S)=\frac{\mathrm{Var}\,\mathbb E[h(Z)\mid\mathcal F_S]-\mathrm{Var}\,\mathbb E[h(Z)\mid\mathcal F_\varnothing]}{\mathrm{Var}\,h(Z)-\mathrm{Var}\,\mathbb E[h(Z)\mid\mathcal F_\varnothing]}\in[0,1].$$
  - Properties: $d_h(\varnothing)=0$, $d_h(\Lambda^+)=1$, and it is monotone.
  - **Estimate:** sample $\mathbb Q$ under $S$ and under $\varnothing$ ($m=0$) for the inner means, then take the variances over data contexts.
- **Möbius transform:** $\mu_h(A)=\sum_{A'\subseteq A}(-1)^{|A\setminus A'|}d_h(A')$ for $A\subseteq U$.
  - Singletons give main effects.
  - $|A|\ge2$ gives interactions: positive is synergy. With dependent inputs a term can be negative, which is redundancy-like.
- **Shapley effects:** $\phi_k=\sum_{A\ni k}\mu_h(A)/|A|$ (Owen).
- **Minimal δ-determining sets:** $\mathrm{Min}_\delta(h)=\min\{S:d_h(S)\ge1-\delta\}$. Their DNF is the concept's *signature*.

**Galois connection / FCA.**
- Define the incidence $R_\delta=\{(S,h):d_h(S)\ge1-\delta\}$ between lag sets and a bank $H$ of latent statistics.
- The derivation operators are:
  - $S^\uparrow=\Phi_\delta(S)=\{h\in H:d_h(S)\ge1-\delta\}$;
  - $h^\downarrow=\{S:d_h(S)\ge1-\delta\}$, which is upward closed.
- The formal concepts form a complete lattice. **That lattice is the "concept algebra"**, and it links input concepts to latent concepts.

**The SAE dunk, made precise.**
- $d_h$ needs the **on-manifold conditional** $\kappa_S$.
- Perturbation and ablation use off-manifold baselines (Janzing et al.; Frye et al.).
- So SAEs can *supply* the $h$'s; only G supplies the $d$'s.

## 5. Score algebra and the interaction field

- Let $A,A',C\subseteq\Lambda^+$ be disjoint. Abbreviate $s_X=s_X(z,t)$.
- By Bayes, the $z$-independent normalizers cancel:
$$R_{A,A'\mid C}(z,t):=s_{A\cup A'\cup C}-s_{A\cup C}-s_{A'\cup C}+s_C=\nabla_z\,\mathrm{pmi}_t\big(x_{n-A};x_{n-A'}\mid Z_t{=}z,\mathcal F_C\big).$$
  - In velocity units, $R^s=-\frac{1-t}{t}R^v$. The $z$ terms cancel because the coefficients sum to 0.
- **Composable diffusion is exact iff $R\equiv0$.** That is Liu et al.'s "AND by adding scores", and it requires $x_{n-A}\perp x_{n-A'}$ given $(Z_t,\mathcal F_C)$.
- So $R$ is a **synergy field**: where in latent space, and at which noise level, the latent changes how two lag sets depend on each other. It is the score-level Möbius term from §4.
- **Exercise / conjecture:** relate $\int w(t)\,\mathbb E\|R\|^2dt$ to the conditional interaction information.
- **CFG:** $v_\bot+w(v_S-v_\bot)$ is a tilted score. It does not sample the tilted law exactly (Bradley & Nakkiran), so CFG "negation" is heuristic. This is the one place $\bot$ enters.

## 6. Discovered concepts, and linking them to inputs

**Candidate banks $H$:**
1. Clusters of $Z\sim\mathbb Q$, or of $Z\sim\kappa^{\mathbb Q}_S$.
2. V-measurable half-spaces: linear probes on $Z$ or $Z^{(\ell)}$.
3. SAE features on `metrics.residual_stream(decode(Z))`.
4. Decoded next-token logits.

**Linking step:**
- Map each $h$ to its Möbius signature $(\mu_h(A))_{A\subseteq U}$.
- Cluster the $h$'s by signature. The resulting **concept classes** are statistics with the same dependence on context lags.
- Check against Park et al.'s hierarchy: if $h$ refines $h'$, expect $\mathrm{Min}(h)$ to refine $\mathrm{Min}(h')$.

## 7. Depth

- **G has its own layer identity:** the learned `depth_embed [12,384]` (`ldm/dit.py`).
  - The VAE encoder is block-agnostic.
  - `block_embed` is decode-side only.
- **Depth lattice.**
  - Per-token $t$ would let G estimate $\kappa_{S,D}=\mathbb P(Z^{(D^c)}\in\cdot\mid Z^{(D)},\mathcal F_S)$ by holding $t=0$ on the blocks in $D$.
  - Training draws per-token $t$ in only 10% of batches, and logit-normal never reaches $t=0$. So this needs a Diffusion-Forcing-style change.
  - Games then live on $2^U\times2^{\{0..11\}}$: *conditional* cross-layer structure that crosscoders can't express.

## 8. Exercises and open questions

1. Verify the $g_*$ derivation and the claim that path KL equals endpoint KL. How should the Dirac $\kappa_{\Lambda^+}$ at the top be treated? (Options: truncate $t$, or only use $S\subsetneq\Lambda^+\cap[1,n]$.)
2. Is $m\mapsto\iota(S_m)$ concave, i.e. diminishing returns per lag? Where does it fail, and does that failure mark synergy?
3. Relate $\mathbb E\|R\|^2$ to conditional interaction information (§5).
4. Is the projectivity defect a better fidelity metric for G than FD?
5. Choose the ground set $U$: lags or lag blocks? Möbius cost is $2^{|U|}$, so it needs $k\le8$ or sampling-based Shapley.
6. Data vs model measure: report under $\mathbb Q$ and validate $d_h$ on held-out real $(x,Z)$ pairs. The endpoints $d_h(\varnothing)$ and $d_h(\Lambda^+)$ can be checked directly.

**Cheapest first checks (proposed, not run):**
- $\iota(S_m)$ and $d_h(S_m)$ along the suffix chain. No retraining is needed: the chain and the $m=0$ base are already in π.
- A sampler with $g_*$ in `em_sample`.

## 9. Sources

**Diffusion and flow foundations (§1)**
- Song et al., *Score-Based Generative Modeling through SDEs*, arXiv 2011.13456.
- Song, Durkan, Murray, Ermon, *Maximum Likelihood Training of Score-Based Diffusion Models*, 2101.09258. The Girsanov/KL bound.
- Kingma, Salimans, Poole, Ho, *Variational Diffusion Models*, 2107.00630.
- Kingma & Gao, *Understanding Diffusion Objectives as the ELBO with Simple Data Augmentation*, 2303.00848.
- Albergo, Boffi, Vanden-Eijnden, *Stochastic Interpolants*, 2303.08797. The free-$g$ family and KL bounds.
- Lipman et al., *Flow Matching*, 2210.02747.
- Liu, Gong, Liu, *Flow Straight and Fast* (rectified flow and Reflow), 2209.03003.
- Esser et al., *Scaling Rectified Flow Transformers* (SD3, logit-normal), 2403.03206.

**Information from denoisers (§2)**
- Guo, Shamai, Verdú, *Mutual Information and MMSE in Gaussian Channels*, IEEE TIT 2005.
- Kong, Brekelmans, Ver Steeg, *Information-Theoretic Diffusion*, 2302.03792.
- Kong et al., *Interpretable Diffusion via Information Decomposition*, 2310.07972. **The closest prior art**: pointwise MI attribution with conditional denoisers.

**Lattices, games, sensitivity (§3–4)**
- Shannon, *The Lattice Theory of Information*, 1953.
- Davey & Priestley, *Introduction to Lattices and Order*. Galois connections.
- Ganter & Wille, *Formal Concept Analysis*. Concept lattices.
- Sobol', global sensitivity indices, 1993/2001.
- Owen, *Sobol' Indices and Shapley Value*, SIAM/ASA JUQ 2014.
- Song, Nelson, Staum, *Shapley Effects for Global Sensitivity Analysis*, SIAM/ASA JUQ 2016.
- Owen & Prieur, *On Shapley Value for Measuring Importance of Dependent Inputs*, SIAM/ASA JUQ 2017.
- Grabisch, *Set Functions, Games and Capacities in Decision Making*, 2016. Möbius and interaction indices.
- Williams & Beer, *Nonnegative Decomposition of Multivariate Information* (PID), 1004.2515.
- Xu et al., *V-information*, 2002.10689.

**On-manifold vs off-manifold attribution (the dunk)**
- Janzing, Minorics, Blöbaum, 1910.13413.
- Frye et al., *Shapley Explainability on the Data Manifold*, 2006.01272 (verify). They use generative models to obtain conditional distributions, the same move as G.

**Score composition (§5)**
- Du, Li, Mordatch, *Compositional Visual Generation with EBMs*, 2004.06030.
- Liu et al., *Composable Diffusion*, 2206.01714.
- Du et al., *Reduce, Reuse, Recycle*, 2302.11552. Shows that score summation is not product sampling.
- Bradley & Nakkiran, *CFG is a Predictor-Corrector*, 2408.09000.
- Wang, Gui, Negrea, Veitch, *Concept Algebra for (Score-Based) Text-Controlled Generative Models*, 2302.03693 (verify). **It uses the name "concept algebra", so we must position against it.**

**Already in our orbit**
- Park et al., 2406.01506.
- Sahoo et al., MDLM, 2406.07524.
- Diffusion Forcing, 2407.01392.
- Kadkhodaie et al., 2310.02557.
- Crosscoders (Anthropic, 2024).
- GLP. See `brainstorming_recap_1011.md`.
