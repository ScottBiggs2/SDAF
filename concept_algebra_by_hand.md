# Exposition
So we assume our generator $G$ is at a global optimum and generates sequences of latents over time: 
$$ G \rightarrow \{ \{z_{0,1}, z_{0,0.99},..., z_{0,t}\}, ..., \{z_{11,1}, z_{1,0.99},..., z_{0,t}\} \}$$

Which we can write more cleanly as,

$$ \mathcal{Z} = \{z_0,z_1,...,z_{11}\}$$

Then $\mathcal{Z}_t$ is the generators snapshot at time $t$, and the trace output is the concatentation of all $\mathcal{Z}_t$ on the time axis we can call $\xi$. 

Now $G$ operates inside the latent of a VAE, with encoder $E$ and decoder $D$, which compresses the activations of a block with index $i$ of a GPT-2 model. The GPT-2 model is a deterministic function which processes a prompt, $P$, and returns a response, $R$: $F(p)\rightarrow R$ by producing a chain of activations $A_0,...,A_{11}$. We can write the set of prompts as $\mathcal{P}$ and activations as $\mathcal{A}$. Each activation in the chain is also a deterministic function of the prompt, $A_{i}(p)$. The distribution over prompts in $\mathcal{P}$ is $\pi$. 

We want to build a $\sigma$-algebra on $\xi$ to detect and operate with latent concepts in the generator. 

What is a concept? A high level learned feature inside the activations. The goal here is to design a framework that allows us to build them from the prompts, and then do work with them. 

Since $E$ is not block conditioned, there is a deterministic map: 
$$ \Psi = E \circ F, \ \Psi: \mathbb{R}^{|A_i|} \rightarrow \mathbb{R}^{|z_i|}, \ \Psi(p\in\mathcal{P}) = \{..., z_i, ...\}$$

But in the decoding, we only see the latent means $\mu_i = \mu(z_i)$, with a Gaussian prior, so $\Psi$ is also a deterministic map directly to $\mu_i$ sets. 

This means that we can use the language of measure theory under the probability measure to analyze these artifacts. 

Our generator $G$ runs the reverse diffusion process from $\mathcal{N}(0, \sigma I)$ to $\mathcal{Z}$, producing $\xi$ conditioned on the target block idx $i$ an the prompt $p$. Because the prompts seen by the DiT are masked, there is always a genuine distribution and not simple regression, and the function is not deterministic. We roll the masking policy into $\pi$ over $p\in\mathcal{P}$. 

There are more details to work our here regarding what the spread of this distribution is, and how it could be measured. 

# Idea:

We want to be able to build a framework where we can use sets of prompts to distill these algebras. Let's begin by assuming that a concept is some specific activation behavior $\tilde{A}\in \mathcal{Z}$. We can see how these evolve by studying $\xi$. For example, 

$$C = \{ p\in \mathcal{P} | \ p \text{ is about painting}\}$$

We can transport this subset of $ B \subseteq \mathcal{P}$ with $\Psi$ to get features in $\mathcal{Z}$. 

Now we can use small generator sets of concepts to build a $\sigma$-algebra, and find its unique atoms/decompositon. 

This should allow logical/set operations with these concept $\sigma$-algebras (which are probably technically Borel $\sigma$-algebras, $\mathcal{B}$). 




