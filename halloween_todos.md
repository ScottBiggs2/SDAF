# A Methods and Experiments Wishlist:

## VAE:

### Method:
* Retrain w/ latend dim 256 with fixed free bits/beta to reduce the odds of dead dimensions in the latent. 
    * Is it also worth deepening or otherwise boosting the VAE model size? Maybe not...
* Apply the Stable Diffusion trick (here or to the DiT system)
* Bump up the losses of the input and output layer, just a constant factor of maybe 2.5 or 5x? Since these two blocks almost more than any others determine our downstream performance. 
* Retrain on 2B tokens

### Evaluation:
I want to evaluate the VAE in-flight in several ways, including: 
* Loss 
* train and val top-1 prediction agreement of reconstructions vs originals
* KL

And after the flight I want a survey of:
* Loss (aggregate, by block, and by model compoment/layer type)
* KL
* train and val top-1 predictions of recons vs originals
* train and val delta-ppl of recons vs originals (reporting both)

And when I say "... of recons vs originals", I mean that these are havested in two settings: 
1.) Aggregate: The entire model is encoded and decoded in order. So, you would take block one, compress, decompress, feed it into block two, compress, decompress, feed into block 3, .... etc. 
2.) Block-wise: You only encoder and decode a single block, so we can isolate the impacts across blocks. So, @0 would mean that you compress and decompress block zero, and feed through the remainder of the model as normal. The Loss and KL stats should be reported both in aggregate as well as at each block in the stack, so we can build an upper diagonal heatmap to visualize where exactly the VAE loses info. 


## DiT: 

### Methods: 
* Beef: We can just make it bigger I can justify using block zero and one of the dLLM, and I can also see that we should not freeze those weights. Similarly, we *obviously* should be using a cosine lr-scheduler for this (and probably the VAE too...)
* Beefier: same vein, can we reasonably bump the expressive power of the DiT conditioning or the model itself? This can be model size, integration steps, etc.

### Evaluation: 
Here we must be extremely thorough... 

In-flight: 
* Loss (agg and by block)
* train and val top-1 prediction agreement of reconstructions vs originals

And after the training run:
* CE of the student and teacher LM-head vs true (so we can see the two in context)
* train and val top-1 prediction agreement of reconstructions vs originals
* train and val delta-ppl of recons vs originals (reporting both)


## Extras 

Again, I would love the heatmaps, since we again know that mistakes early in the DiT (ie, on the latent patch for block zero) will cascade. 

Now the big question, what could I be overlooking? Frechet Distances? MMLU/HellaSwag? 

The TLDR here is that we need to be focused and thorough. I do not care about the tradeoffs between dim 128 and 256 or 512 or even 2048 (GLP operates directly in 4096, so even that high is in principle possible...). I care that we create a VAE that produces meaningful encodings and that our generator learns to produce strong prompt-conditioned latents on decodinng. There is not time to explore every niche, this is a fundamentally new approach, and I will be happy to rake in the citations as others explore those questions in future work. 

