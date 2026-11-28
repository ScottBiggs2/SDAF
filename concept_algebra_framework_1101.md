# Concept algebra framework (11-01)

Discussion notes, not a spec. This doc supersedes the *framing* of `concept_algebra_1027.md` and builds on Scott's `concept_algebra_by_hand.md`.

**What changed since 10-27.**
- The 10-27 doc studied the **positional** lattice $\mathcal F_S=\sigma(\text{tokens at lags }S)$. That answers "which tokens determine Z", not "which concepts".
- Here a **concept is an event on the prompt side**, $C\subseteq\mathcal X$, for example "about painting". A concept family generates its own sub-σ-algebra of $\sigma(x)$, and it is generally not positional.
- The 10-27 machinery carries over when $\mathcal F_S$ is replaced by a concept σ-algebra $\mathcal G$: kernels, I-MMSE, Möbius games, the interaction field. The positional lattice survives as a secondary question (§9).

**Standing assumptions.**
- G is at optimum on the conditions it was trained on, as in **Laws** in the 10-27 doc §0. Anything beyond that is labeled as a claim, a conjecture or an exercise.
- **Code conventions:**
  - `flow.py` uses $t=1$ for noise.
  - The condition window is locked to GPT-2's context, $W=L=256$ (D18).

---

## 0. Setup and notation

| Object | Symbol | Notes |
|---|---|---|
| Sequence space | $\mathcal X$; $x=x_{0:L-1}$ | WikiText-103 packed sequences |
| Position | $n\in[32,L-1]$ | GPT-2 reads exactly $x_{0:n}$ |
| GPT-2 | $F$; activations $A_\ell(x_{0:n})\in\mathbb R^{768}$ at position $n$, $\ell\in\{0..11\}$ | Deterministic |
| VAE | encoder mean $E$ (shared, **block-agnostic**), decoder $D(\cdot,\ell)$ (block-conditioned) | rev7B / v2 |
| Latent map | $\Psi_\ell=E\circ A_\ell:\ \mathcal X\times[32,L-1]\to\mathbb R^{128}$; $\Psi=(\Psi_0,\dots,\Psi_{11})$ | Scott's Ψ, with domain the prompt space |
| Clean latent | $Z=\Psi(x_{0:n})\in\mathbb R^{12\times128}$, block $Z^{(\ell)}$ | Deterministic given the tokens |
| Noised latent | $Z_t$, with $Z_t\mid Z\sim\mathcal N\big((1-t)Z,\ t^2I\big)$ | $Z_0=Z$, $Z_1$ is noise |
| Generator path | $\xi=(Z_t)_{t\in[0,1]}$ | Scott's ξ. Its law depends on the sampler (§2) |
| Data law | $\mathbb P$ on $(x,n,Z)$ | Same as 10-27. **Scott's draft π (prompt law) is the $x$-marginal of $\mathbb P$** |
| Masking law | $\pi$ | Decides *what G is conditioned on*, never *which prompt is drawn*. Keep it separate from $\mathbb P$ |
| Model | $\mathbb Q$: G's kernels, **including a named sampler** | |
| Concept | $C\subseteq\mathcal X$, measurable | Prompt-side event |
| Concept family | $\mathcal C=\{C_1,\dots,C_k\}$ | |
| Concept σ-algebra | $\mathcal G_{\mathcal C}=\sigma(C_1,\dots,C_k)\subseteq\sigma(x)$ | |
| Cells (atoms) | $a\in\{0,1\}^k$, $\ C_a=\bigcap_i C_i^{a_i}$ where $C^1=C,\ C^0=C^c$ | The nonempty Venn cells |

**Corrections to the by-hand draft.**
1. **G is not conditioned on block index.**
   - It generates all 12 blocks jointly as 12 depth tokens, and `depth_embed` is its only layer identity.
   - The block index enters only in the VAE decoder.
   - So $\xi$ is a path in $\mathbb R^{12\times128}$, not one path per block.
2. **The two π's are different objects.**
   - Folding masking into the prompt law hides the case where the kernel is a Dirac mass. That happens when the condition reveals the whole prefix, so G has nothing to marginalize and there is no genuine distribution.
   - Masking changes the conditioning σ-algebra, not the prompt.
3. **A concept is not a point $\tilde A\in\mathcal Z$.** Its latent counterpart is a **law** or a **posterior** (§3), not a set.

**Two kinds of concept.**
- **Prompt-side:** $C\subseteq\mathcal X$, e.g. "about painting". This is the subject of this doc.
- **Response-side:** an event in $Z$ through decoding, e.g. "the next token is a color", $h(Z)=\mathbf 1[\arg\max D(Z)\in V_{\text{color}}]$.
  - This is the 10-27 determination game with this $h$: which prompt information decides it.
  - The two directions meet in §9.

---

## 1. No-go: pushing sets forward through Ψ is trivial

**Claim.** Suppose $\Psi$ is injective on the support of $\mathbb P$ (near-injectivity of $(x_{0:n})\mapsto Z$). Then
$$\sigma\big(\Psi(C_1),\dots,\Psi(C_k)\big)\big|_{\Psi(\mathcal X)}\;\cong\;\mathcal G_{\mathcal C},$$
and the atoms are exactly the images $\Psi(C_a)$ of the Venn cells.

**Consequences.**
- **The atoms carry no information from G, the VAE, or GPT-2.** They are the Venn diagram of the labels.
- **The "Borel" structure degenerates.** $\mathbb P$ is empirical, so $\Psi(C)$ is a finite point cloud, which is Lebesgue-null.
- **Image sets don't commute with complements.** $\Psi(C^c)=\Psi(C)^c$ fails without injectivity, and even with it, holds only inside $\Psi(\mathcal X)$.

**So move measures, not sets.** Push forward laws $\mathbb P(Z\in\cdot\mid C)$ and conditional expectations $\mathbb E[\mathbf 1_C\mid\cdot]$. Noise ($t>0$) is what makes these non-degenerate.

---

## 2. The time axis needs the stochastic sampler

**The ODE collapses $\xi$.**
- Euler/ODE sampling is a deterministic flow map $\phi_{1\to t}$, and it is a bijection.
- So along an ODE path $\sigma(Z_t)=\sigma(Z_1)$ for every $t$, and the snapshots carry **no graded information**.
- This is a statement about the *sampler*, not the training objective (§2.3).

**The canonical forward SDE.**
- The RF interpolant has marginals $Z_t\mid Z\sim\mathcal N((1-t)Z,t^2I)$. They are the marginals of the linear SDE
$$dZ_t=f(t)Z_t\,dt+g_*(t)\,dB_t,\qquad f=-\frac1{1-t},\qquad g_*^2=\frac{d\sigma_t^2}{dt}-2f\sigma_t^2=\frac{2t}{1-t}.$$
- This forward process is Markov in $t$ and independent of the condition.
- **Under it, $\sigma(Z_t)$ loses information about $Z$ as $t$ grows**, by data processing along the chain $x\to Z\to Z_s\to Z_t$ for $s<t$.
- **Reverse-time SDE.** Run from $t=1$ to $0$ with the true score, the path has the same joint law as this forward chain:
$$dZ=\big[v-\tfrac{g_*^2}{2}s\big]dt+g_*\,d\bar B,\qquad s=-\frac{Z+(1-t)v}{t}.$$
  Here $v$ is G's velocity.
- **Upshot.** Snapshot σ-algebras along a $g_*$-sampled $\xi$ mean what Scott's draft wants them to mean.

### 2.1 Discretization: ancestral step

$g_*^2$ diverges at $t=1$, and the drift contains a $Z/(1-t)$ term, so naive Euler–Maruyama in `em_sample` (constant `churn`) is the wrong tool. Use the exact Gaussian posterior step instead.

**The step.** For $0\le s<t\le1$, with $\alpha_t=1-t$ and $\sigma_t=t$:
$$a=\frac{1-t}{1-s},\qquad b^2=t^2-a^2s^2,\qquad \hat Z=Z_t-t\,v(Z_t,t),$$
$$Z_s\sim\mathcal N\Big(\frac{a s^2}{t^2}Z_t+\frac{(1-s)b^2}{t^2}\hat Z,\ \ \frac{s^2b^2}{t^2}I\Big).$$

**Properties.**
- At $t=1$ it reduces to $\mathcal N((1-s)\hat Z,\ s^2I)$, with no singularity.
- As the step size goes to zero it converges to the $g_*$ reverse SDE. This is DDPM ancestral sampling in RF coordinates.
- It costs one network call per step, the same as Euler.

**Exercise.** Derive this from $q(Z_s\mid Z_t,Z)$ using $Z_t=aZ_s+b\,\eta$.

### 2.2 Caveats

- **Small-$t$ error amplification.**
  - The score $s=-(z+(1-t)v)/t$ multiplies errors in $v$ by $(1-t)/t$.
  - That is the region where logit-normal training puts little mass, and also where the KL weights below concentrate.
  - First knob if SDE samples are worse than ODE samples: add training mass near $t=0$.
- **More steps.** Stochastic samplers usually need more steps than the ODE for equal endpoint quality.
- **The sampler is part of $\mathbb Q$.** With imperfect $v$, ODE and SDE endpoint laws differ.

**Proposed check (not run).** Compare $g_*$-ancestral samples against Euler ODE samples on the existing gate metrics: per-block cosine, FD, and decode-through-head KL, across step counts.

### 2.3 The training objective is fine

- The RF/v-prediction objective already determines the score.
- A different "canonical" diffusion objective only reweights error across $t$, since all of them are weighted ELBOs.
- So **keep RF training and sample with $g_*$** whenever the time axis matters. The ODE is fine for endpoint-only quantities.

---

## 3. The concept posterior map

**Definition.** For a concept $C$, a flow time $t$, and an optional token condition $\mathcal F$ (default: none),
$$M_C(z,t):=\mathbb P\big(C\mid Z_t=z\big)=\mathbb E[\mathbf 1_C\mid Z_t=z].$$

The latent-side concept algebra is the image of the prompt-side Boolean algebra under $C\mapsto M_C(\cdot,t)$.

**Properties.** Each follows from linearity and positivity of conditional expectation.
- **Normalized:** $M_\varnothing=0$ and $M_{\mathcal X}=1$.
- **Complement:** $M_{C^c}=1-M_C$.
- **Finite additivity:** $M_{C\cup C'}=M_C+M_{C'}-M_{C\cap C'}$.
- **Monotone:** $C\subseteq C'\Rightarrow M_C\le M_{C'}$.
- So $C\mapsto M_C(\cdot,t)$ is a finitely additive, $[0,1]$-valued vector measure. It is a map into functions on latent space, not into sets. **Boolean operations are exact at the level of probabilities.**

**Endpoints in $t$.**
- At $t=0$, injectivity gives $M_C=\mathbf 1_C\circ\Psi^{-1}$. This is hard and trivial (§1).
- At $t=1$, $M_C\equiv\mathbb P(C)$, which is uninformative.
- **For $t\in(0,1)$ the map is soft, and $t$ acts as a resolution scale.**

**Commitment martingale.**
- Draw $\xi$ with the $g_*$ sampler. Let $\mathcal H_t=\sigma(Z_u:u\ge t)$, which grows as $t$ decreases.
- By the Markov property of the forward chain, $\mathbb E[\mathbf 1_C\mid\mathcal H_t]=M_C(Z_t,t)$.
- So $t\mapsto M_C(Z_t,t)$ is a **reverse-time martingale**. It runs from $\mathbb P(C)$ at $t=1$ to $\mathbf 1_C$ at $t=0$.
- Each sampled path gives a **commitment curve** for every concept at once.
- **The ODE path breaks this:** along a deterministic path, $M_C(Z_t,t)$ is not a martingale.

**Commitment time.** $\tau_C^\delta=\sup\{t:\ M_C(Z_u,u)\notin(\delta,1-\delta)\ \text{for all}\ u\le t\}$, the noise level after which the path stays decided.

**Conjecture (hierarchy prediction).** If $C_{\text{fine}}\subseteq C_{\text{coarse}}$ (species ⊂ animal), then the coarse concept commits earlier on the path (larger $t$) than the fine one does.

**Related work.** This is the speciation-time / symmetry-breaking picture from statistical physics:
- Biroli et al. and Raya & Ambrogioni;
- Sclocchi et al., who report hierarchical class commitment in images.

**What would be new here.** The data are activations of a language model, and the hierarchy can be checked against Park et al.

---

## 4. The concept algebra G represents at a given scale

**Exact equality is useless.**
- Let $\kappa_a^t=\mathrm{Law}(Z_t\mid C_a)$ be the latent law of cell $a$ at noise $t$.
- Gaussian convolution is injective on measures: the characteristic function of the noise never vanishes.
- So distinct cells stay distinct for every $t<1$, and an "exact quotient" collapses nothing.

**δ-quotient.** Instead, use divergences:
$$K_t(a,a'):=\mathrm{KL}\big(\kappa^t_a\,\|\,\kappa^t_{a'}\big)=\int_t^1\frac{1-u}{u}\,\mathbb E_{\kappa^u_a}\big\|v_a(Z_u,u)-v_{a'}(Z_u,u)\big\|^2du.$$
- This is the $g_*$ Girsanov identity from 10-27 §1, truncated at $t$. Here $v_a$ is the velocity conditioned on cell $a$ (§6).
- **$K_t$ is non-increasing in $t$** by data processing, and the integral form makes this visible.

**Split time and dendrogram.**
- The split time of two cells is $t^\delta(a,a')=\sup\{t: K_t(a,a')\ge\delta\}$, or the symmetrized version.
- Single-linkage closure of $1-t^\delta$ gives an **ultrametric** on cells.
- That gives a **dendrogram of concept cells indexed by noise level**.
- Cutting it at level $t$ gives a partition of the cells, which generates a sub-σ-algebra
$$\mathcal G^{t}_{\mathcal C}\subseteq\mathcal G_{\mathcal C},\qquad t\mapsto\mathcal G^t_{\mathcal C}\ \text{coarsening in }t.$$
- **$\mathcal G^t_{\mathcal C}$ is "the concept algebra G represents at scale $t$".** Its atoms are the non-trivial atoms the by-hand draft was after. The Venn atoms of §1 are only the $t=0$ end.

**Depth.**
- The integrand splits over the 12 depth tokens: $\|v_a-v_{a'}\|^2=\sum_\ell\|v_a^{(\ell)}-v_{a'}^{(\ell)}\|^2$.
- That gives a **per-block attribution** $K_t=\sum_\ell K_t^{(\ell)}$.
- This is an attribution, **not** $\mathrm{KL}$ of the block-$\ell$ marginal. Marginal per-block laws would need per-block-marginal velocities, which G does not output (10-27 §7, Diffusion-Forcing-style training).

**Exercises.**
- Does single-linkage closure lose anything relevant here, compared with average linkage?
- Is $t^\delta$ stable in δ on a log scale?

---

## 5. Score side: concepts are fields, not directions

**Guidance identity.** With concept-conditioned scores $s_C$ and unconditional $s_\varnothing$,
$$\nabla_z\log M_C(z,t)=s_C(z,t)-s_\varnothing(z,t)=-\frac{1-t}{t}\big(v_C-v_\varnothing\big).$$
- A concept therefore induces a **vector field over $(z,t)$**.
- **Testable consequence of the linear representation hypothesis:** the field is approximately constant in $z$, at least at small $t$.
- SAE steering adds a constant vector. **Constancy becomes a measurable property, not an assumption.**

**AND.**
$$s_{C\cap C'}-s_\varnothing=(s_C-s_\varnothing)+(s_{C'}-s_\varnothing)+\underbrace{\nabla_z\,\mathrm{pmi}_t(C;C'\mid z)}_{R_{C,C'}(z,t)}.$$
- This is the 10-27 §5 interaction field at concept level.
- Adding concept scores ("composable diffusion") is exact iff $R\equiv0$, i.e. $C\perp C'\mid Z_t$.

**NOT and OR.** These need the posteriors themselves, not just their gradients.
- NOT: $\nabla\log M_{C^c}=-\frac{M_C}{1-M_C}\nabla\log M_C$.
- OR: use inclusion–exclusion (§3).
- The log-ratio $\log M_C$ needs an integral, not just a score evaluation. Use the ODE likelihood or the diffusion-classifier ELBO difference (Li et al.).

**CFG caveat.** Guidance with weight $w$ does not sample the tilted law exactly (Bradley & Nakkiran). Treat negation-by-guidance as a heuristic.

---

## 6. Getting concept-conditioned velocities out of G

**Tower identity.** At optimum, the concept kernel is a mixture of token kernels:
$$\kappa_C=\mathbb E\big[\kappa_{\text{full}}(\cdot\mid x)\ \big|\ x\in C\big],\qquad v_C(z,t)=\mathbb E\big[v_x(z,t)\mid Z_t=z,\ x\in C\big].$$

**(a) Mixture, no retraining.**
- Sampling is trivial: draw $x\in C$ from $\mathbb P$, then run G conditioned on $x$.
- $v_C$ is a **posterior-weighted** average of $v_x$, with weights $\propto p_t(z\mid x)$. Those need per-prompt likelihoods, which are expensive over many prompts.
- Good for sample-based quantities: two-sample tests between cells, commitment curves under (b)'s posteriors. Poor for score-based ones.

**(b) Concept channel (recommended).**
- **Design.** Add a multi-hot concept input $c\in\{0,1\}^k$ as another conditioning channel, with per-concept dropout to "unknown". This follows the CFG-null pattern G already uses.
- **What it gives.** $v_a$ directly for every cell, and $v_\varnothing$ when all concepts are dropped.
- **Concept dropout trains the concept lattice** in the same way that `spans` trains the positional one.
- **Joint with tokens.** Train with token masking as well. With full tokens the label is redundant, since $C$ is a function of $x$. With masked tokens the label adds information.
- **Cost.** Concepts are chosen up front, and they need labels.
- **Label sources:**
  - WikiText is Wikipedia, so **article identity** is a free, fine-grained label. Titles map to categories as well.
  - LLM tagging for anything else.

**Discovery variant.**
- Use **articles as the atoms** ($\sim$28k labels, one embedding table).
- Let the §4 dendrogram merge them by split time.
- **The hierarchy is then discovered by G**, not supplied. This is the direct answer to "SAEs are unsupervised".

**Consistency check for (b).** The channel's $\kappa_C$ must match the (a) mixture on held-out prompts. This is the concept-level projectivity defect, and it doubles as a fidelity metric.

---

## 7. Information quantities

- **Concept information (I-MMSE):**
$$I(Z;\mathbf 1_C)=\int_0^1\frac{1-t}{t}\,\mathbb E\|v_{\mathbf 1_C}-v_\varnothing\|^2dt.$$
  Here $v_{\mathbf 1_C}$ conditions on the indicator, i.e. on the cell of $\{C,C^c\}$.
- **Information resolved at scale $t$:** the integrand restricted to $[t,1]$ gives $I(Z_t;\mathbf 1_C)$. Concept commitment is visible as **where along $t$ the information density lives**.
- **Concept-family games.**
  - Define $\iota(\mathcal C')=I(Z;\mathcal G_{\mathcal C'})$ for $\mathcal C'\subseteq\mathcal C$. This is a game on $2^{\mathcal C}$.
  - Its Möbius transform gives concept interaction information. Positive terms mean the latent represents the concepts *jointly*, beyond the individual concepts.
  - This works by the same algebra as 10-27 §4, with a different ground set.

---

## 8. What only G provides

| Quantity | Needs G? | Why |
|---|---|---|
| Venn-cell laws at $t=0$ from full prompts | **No** | Data plus $\Psi$ give them directly |
| $M_C(z,t)$ for $t>0$ | Weakly | A probe trained on noised latents could estimate it. G gives it with no chosen functional form, plus its gradient field |
| Concept fields $s_C-s_\varnothing$; LRH constancy test | Yes | Needs conditional scores |
| Split-time dendrogram $\mathcal G^t_{\mathcal C}$ | Yes | Needs $v_a$ at every $t$ |
| Concept laws under **partial evidence** (masked tokens) | Yes | Needs on-manifold marginalization over unseen tokens |
| On-manifold sampling from Boolean cells ($C\cap C'^c$), decoded | Yes | **Head-to-head with SAE additive steering:** decode-through-head KL and naturalness |
| Commitment curves along sampled paths | Yes | Needs the $g_*$ path law |

**The dunk, stated carefully.**
- SAEs give a fixed dictionary of directions, read off one representation.
- G gives concept *fields* and *laws*, on-manifold, at every resolution $t$, under partial evidence.
- **SAE features can be plugged in as response-side concepts (§9).** The framework subsumes them rather than competing with them.

---

## 9. Bridge to the positional lattice (10-27)

- **Prompt-side concepts with partial tokens.**
  - $\mathbb P(C\mid x_{n-S})$ is a text-side quantity and doesn't need G.
  - The G quantity is $\mathbb P(C\mid Z_t,x_{n-S})$: what the latent adds beyond the visible tokens.
  - It is computable with joint token+concept conditioning (§6b).
- **Response-side concepts.**
  - For $h(Z)$ (a decoded event, or an SAE feature on the decoded residual), the 10-27 determination game $d_h(S)$ and its Möbius terms apply unchanged.
  - The cross object $d_h$ over the **concept** lattice, $\mathrm{Var}\,\mathbb E[h(Z)\mid\mathcal G_{\mathcal C'}]$, is the bridge.
  - It says **which prompt concepts determine which response concepts**.

---

## 10. Open questions and exercises

1. Derive the ancestral step (§2.1). Confirm that it is the $g_*$ discretization in the step-size limit.
2. Prove the commitment-martingale claim carefully. What changes with an imperfect $v$, where the sampled path law is $\mathbb Q$, not $\mathbb P$?
3. Is the hierarchy prediction in §3 true for article → category? What is the right δ?
4. Does the concept field $s_C-s_\varnothing$ become *more* constant in $z$ at small $t$, as the LRH predicts, or less?
5. Choosing the concept vocabulary: articles (fine, free) vs. LLM-tagged topics (coarse, chosen). Is the label noise in the latter acceptable?
6. Response-side vs prompt-side: what are the first pairs worth measuring in §9?

**Cheapest first checks (proposed, not run).**
1. $g_*$-ancestral vs Euler ODE sample quality (§2.2). No retraining.
2. Mixture-route two-sample tests between a handful of article cells across $t$ (§6a). This gives a crude dendrogram with no retraining.
3. Only then: the concept channel.

---

## 11. Sources

**Sampler and SDE (§2)**
- Song et al., *Score-Based Generative Modeling through SDEs*, arXiv 2011.13456.
- Ho, Jain, Abbeel, *DDPM*, 2006.11239. The ancestral sampler.
- Albergo, Boffi, Vanden-Eijnden, *Stochastic Interpolants*, 2303.08797.
- Kingma & Gao, *Diffusion objectives as the ELBO*, 2303.00848.

**Posteriors, guidance, classification (§3, §5)**
- Dhariwal & Nichol, *Diffusion Models Beat GANs*, 2105.05233. Classifier guidance and the score-difference identity.
- Ho & Salimans, *Classifier-Free Diffusion Guidance*, 2207.12598.
- Li et al., *Your Diffusion Model is Secretly a Zero-Shot Classifier*, 2303.16203.
- Bradley & Nakkiran, *CFG is a Predictor-Corrector*, 2408.09000.

**Commitment, speciation, hierarchy (§3, §4)**
- Biroli, Bonnaire, de Bortoli, Mézard, *Dynamical Regimes of Diffusion Models*, 2402.18491 (verify).
- Raya & Ambrogioni, *Spontaneous Symmetry Breaking in Generative Diffusion Models*, 2305.19693 (verify).
- Sclocchi, Favero, Wyart, *A Phase Transition in Diffusion Models Reveals the Hierarchical Nature of Data*, 2402.16991 (verify).

**Concepts in LMs (§5, §8)**
- Park, Choe, Veitch, *The Linear Representation Hypothesis*, 2311.03658.
- Park et al., *Geometry of Categorical and Hierarchical Concepts*, 2406.01506.
- Wang, Gui, Negrea, Veitch, *Concept Algebra for Score-Based Text-Controlled Generative Models*, 2302.03693. **Same name; we must position against it.** Their concepts are text-prompt subspaces in image models. Ours are prompt-side events with latent laws over LM activations.

**Information (§4, §7)**
- Guo, Shamai, Verdú, *I-MMSE*, IEEE TIT 2005.
- Kong et al., *Interpretable Diffusion via Information Decomposition*, 2310.07972.

**Composition (§5)**
- Liu et al., *Composable Diffusion*, 2206.01714.
- Du et al., *Reduce, Reuse, Recycle*, 2302.11552.
