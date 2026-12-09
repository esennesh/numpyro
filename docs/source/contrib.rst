Contributed Code
================

Nested Sampling
~~~~~~~~~~~~~~~
Nested Sampling is a non-MCMC approach that works for arbitrary probability models, and is particularly well suited to complex posteriors:

* `NestedSampler <https://num.pyro.ai/en/latest/contrib.html#nested-sampling>`_ offers a wrapper for `jaxns <https://github.com/Joshuaalbert/jaxns>`_. See `JAXNS's readthedocs <https://jaxns.readthedocs.io/en/latest/>`_ for examples and `Nested Sampling for Gaussian Shells <https://num.pyro.ai/en/stable/examples/gaussian_shells.html>`_ example for how to apply the sampler on numpyro models. Can handle arbitrary models, including ones with discrete RVs, and non-invertible transformations.

.. autoclass:: numpyro.contrib.nested_sampling.NestedSampler
    :members:
    :undoc-members:
    :show-inheritance:
    :member-order: bysource


Stein Variational Inference
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Stein variational inference (SteinVI) is a family of VI techniques for approximate Bayesian inference based on
Stein’s method (see [`1 <steinvi-ref-1_>`__] for an overview). It is gaining popularity as it combines
the scalability of traditional VI with the flexibility of non-parametric particle-based methods.

Stein variational gradient descent (SVGD) [`2 <steinvi-ref-2_>`__] is a recent SteinVI technique which uses iteratively moves a set of
particles :math:`\{z_i\}_{i=1}^N` to approximate a distribution p(z).
SVGD is well suited for capturing correlations between latent variables as a particle-based method.
The technique preserves the scalability of traditional VI approaches while offering the flexibility and modeling scope
of methods such as Markov chain Monte Carlo (MCMC). SVGD is good at capturing multi-modality [`3 <steinvi-ref-3_>`__].

``numpyro.contrib.einstein`` is a framework for particle-based inference using the Stein mixture inference algorithm [`4 <steinvi-ref-4_>`__].
The framework works on Stein mixtures, a restricted mixture of guide programs parameterized by Stein particles.
Similarly to how SVGD works, Stein mixtures can approximate model posteriors by moving the Stein particles according
to the Stein forces. Because the Stein particles parameterize a guide, they capture a neighborhood rather than a
single point.

``numpyro.contrib.einstein`` mimics the interface from ``numpyro.infer.svi``, so trying SteinVI requires minimal
change to the code for existing models inferred with SVI. For primary usage, see the
`Bayesian neural network example <https://num.pyro.ai/en/latest/examples/stein_bnn.html>`_.

The framework currently supports several kernels, including:

- `RBFKernel`
- `LinearKernel`
- `RandomFeatureKernel`
- `MixtureKernel`
- `GraphicalKernel`
- `RadialGaussNewtonKernel`


SteinVI based examples include:

- The `Bayesian neural network example <https://num.pyro.ai/en/latest/examples/stein_bnn.html>`_.
- The `deep Markov example <https://num.pyro.ai/en/latest/examples/stein_dmm.html>`_.

**References**

1.  .. _steinvi-ref-1:

    *Stein's Method Meets Statistics: A Review of Some Recent Developments.* 2021.
     Andreas Anastasiou, Alessandro Barp, François-Xavier Briol, Bruno Ebner,
     Robert E. Gaunt, Fatemeh Ghaderinezhad, Jackson Gorham, Arthur Gretton,
     Christophe Ley, Qiang Liu, Lester Mackey, Chris. J. Oates, Gesine Reinert,
     Yvik Swan.

2.  .. _steinvi-ref-2:

    *Stein Variational Gradient Descent: A General-Purpose Bayesian Inference Algorithm.* 2016.
     Qiang Liu, Dilin Wang. NeurIPS

3.  .. _steinvi-ref-3:

    *Nonlinear Stein Variational Gradient Descent for Learning Diversified Mixture Models.* 2019.
     Dilin Wang, Qiang Liu. PMLR

4.  .. _steinvi-ref-4:

    *ELBOing Stein: Variational Bayes with Stein Mixture Inference.* 2024.
     Ola Rønning, Eric Nalisnick, Christophe Ley, Padhraic Smyth, and Thomas Hamelryck. arXiv:2410.22948.

SteinVI Interface
-----------------
.. autoclass:: numpyro.contrib.einstein.steinvi.SteinVI
.. autoclass:: numpyro.contrib.einstein.steinvi.SVGD
.. autoclass:: numpyro.contrib.einstein.steinvi.ASVGD

SteinVI Kernels
---------------
.. autoclass:: numpyro.contrib.einstein.stein_kernels.RBFKernel
.. autoclass:: numpyro.contrib.einstein.stein_kernels.LinearKernel
.. autoclass:: numpyro.contrib.einstein.stein_kernels.RandomFeatureKernel
.. autoclass:: numpyro.contrib.einstein.stein_kernels.MixtureKernel
.. autoclass:: numpyro.contrib.einstein.stein_kernels.GraphicalKernel
.. autoclass:: numpyro.contrib.einstein.stein_kernels.ProbabilityProductKernel
.. autoclass:: numpyro.contrib.einstein.stein_kernels.RadialGaussNewtonKernel

Stochastic Support
~~~~~~~~~~~~~~~~~~

.. autoclass:: numpyro.contrib.stochastic_support.dcc.StochasticSupportInference
    :members:
    :undoc-members:
    :show-inheritance:
    :member-order: bysource

.. autoclass:: numpyro.contrib.stochastic_support.dcc.DCC
    :members:
    :undoc-members:
    :show-inheritance:
    :member-order: bysource

.. autoclass:: numpyro.contrib.stochastic_support.sdvi.SDVI
    :members:
    :undoc-members:
    :show-inheritance:
    :member-order: bysource


Hilbert Space Gaussian Processes Approximation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This module contains helper functions for use in the Hilbert Space Gaussian Process (HSGP) approximation method
described in [`1 <hsgp-ref-1_>`__] and [`2 <hsgp-ref-2_>`__].

.. warning::
    This module is experimental.

**Why do we need an approximation?**

Gaussian processes do not scale well with the number of data points. Recall we had to invert the kernel matrix!
The computational complexity of the Gaussian process model is :math:`\mathcal{O}(n^3)`, where :math:`n` is the number of data
points. The HSGP approximation method is a way to reduce the computational complexity of the Gaussian process model
to :math:`\mathcal{O}(mn + m)`, where :math:`m` is the number of basis functions used in the approximation.

**Approximation Strategy Steps:**

We strongly recommend reading [`1 <hsgp-ref-1_>`__] and [`2 <hsgp-ref-2_>`__] for a detailed explanation of the approximation method. In [`3 <hsgp-ref-3_>`__] you can find
a practical approach using NumPyro and PyMC.

Here we provide the main steps and ingredients of the approximation method:

    1. Each stationary kernel :math:`k` has an associated spectral density :math:`S(\omega)`. There are closed formulas for the most common kernels. These formulas depend on the hyperparameters of the kernel (e.g. amplitudes and length scales).

    2. We can approximate the spectral density :math:`S(\omega)` as a polynomial series in :math:`||\omega||`. We call :math:`\omega` the frequency.

    3. We can interpret these polynomial terms as "powers" of the Laplacian operator. The key observation is that the Fourier transform of the Laplacian operator is :math:`||\omega||^2`.

    4. Next, we impose Dirichlet boundary conditions on the Laplacian operator which makes it self-adjoint and with discrete spectrum.

    5. We identify the expansion in (2) with the sum of powers of the Laplacian operator in the eigenbasis of (4).

Let :math:`m^\star = \prod_{d=1}^D m_d` be the total number of terms of the approximation, where :math:`m_d` is the number of basis functions used in the approximation for the :math:`d`-th dimension. Then, the approximation formula, in the non-centered parameterization, is:

.. math::

    f(x) \approx \sum_{j = 1}^{m^\star}
    \overbrace{\color{red}{\left(S(\sqrt{\boldsymbol{\lambda}_j})\right)^{1/2}}}^{\text{all hyperparameters are here!}}
    \times
    \underbrace{\color{blue}{\phi_{j}(\boldsymbol{x})}}_{\text{easy to compute!}}
    \times
    \overbrace{\color{green}{\beta_{j}}}^{\sim \: \text{Normal}(0,1)}

where :math:`\boldsymbol{x}` is a :math:`D` vector of inputs, :math:`\boldsymbol{\lambda}_j` are the eigenvalues of the Laplacian operator, :math:`\phi_{j}(\boldsymbol{x})` are the eigenfunctions of the
Laplacian operator, and :math:`\beta_{j}` are the coefficients of the expansion (see Eq. (8) in [`2 <hsgp-ref-2_>`__]). We expect this
to be a good approximation for a finite number of :math:`m^\star` terms in the series as long as the inputs values :math:`x`
are not too close to the boundaries :math:`-L_d` and :math:`L_d`.

.. note::
    Even though the periodic kernel is not stationary, one can still adapt and find a similar approximation formula. However, these kernels are not supported for multidimensional inputs.
    See Appendix B in [`2 <hsgp-ref-2_>`__] for more details.

**Example:**

Here is an example of how to use the HSGP approximation method with NumPyro. We will use the squared exponential kernel.
Other kernels can be used similarly.

    .. code-block:: python

        >>> from jax import random
        >>> import jax.numpy as jnp

        >>> import numpyro
        >>> from numpyro.contrib.hsgp.approximation import hsgp_squared_exponential
        >>> import numpyro.distributions as dist
        >>> from numpyro.infer import MCMC, NUTS


        >>> def generate_synthetic_data(rng_key, start, stop: float, num, scale):
        ...     """Generate synthetic data."""
        ...     x = jnp.linspace(start=start, stop=stop, num=num)
        ...     y = jnp.sin(4 * jnp.pi * x) + jnp.sin(7 * jnp.pi * x)
        ...     y_obs = y + scale * random.normal(rng_key, shape=(num,))
        ...     return x, y_obs


        >>> rng_key = random.key(seed=42)
        >>> rng_key, rng_subkey = random.split(rng_key)
        >>> x, y_obs = generate_synthetic_data(
        ...     rng_key=rng_subkey, start=0, stop=1, num=80, scale=0.3
        >>> )


        >>> def model(x, ell, m, non_centered, y=None):
        ...     # --- Priors ---
        ...     alpha = numpyro.sample("alpha", dist.InverseGamma(concentration=12, rate=10))
        ...     length = numpyro.sample("length", dist.InverseGamma(concentration=6, rate=1))
        ...     noise = numpyro.sample("noise", dist.InverseGamma(concentration=12, rate=10))
        ...     # --- Parametrization ---
        ...     f = hsgp_squared_exponential(
        ...         x=x, alpha=alpha, length=length, ell=ell, m=m, non_centered=non_centered
        ...     )
        ...     # --- Likelihood ---
        ...     with numpyro.plate("data", x.shape[0]):
        ...         numpyro.sample("likelihood", dist.Normal(loc=f, scale=noise), obs=y)


        >>> sampler = NUTS(model)
        >>> mcmc = MCMC(sampler=sampler, num_warmup=500, num_samples=1_000, num_chains=2)

        >>> rng_key, rng_subkey = random.split(rng_key)

        >>> ell = 1.3
        >>> m = 20
        >>> non_centered = True

        >>> mcmc.run(rng_subkey, x, ell, m, non_centered, y_obs)

        >>> mcmc.print_summary()

                      mean       std    median      5.0%     95.0%     n_eff     r_hat
           alpha      1.24      0.34      1.18      0.72      1.74   1804.01      1.00
         beta[0]     -0.10      0.66     -0.10     -1.24      0.92   1819.91      1.00
         beta[1]      0.00      0.71     -0.01     -1.09      1.26   1872.82      1.00
         beta[2]     -0.05      0.69     -0.03     -1.09      1.16   2105.88      1.00
         beta[3]      0.25      0.74      0.26     -0.98      1.42   2281.30      1.00
         beta[4]     -0.17      0.69     -0.17     -1.21      1.00   2551.39      1.00
         beta[5]      0.09      0.75      0.10     -1.13      1.30   3232.13      1.00
         beta[6]     -0.49      0.75     -0.49     -1.65      0.82   3042.31      1.00
         beta[7]      0.42      0.75      0.44     -0.78      1.65   2885.42      1.00
         beta[8]      0.69      0.71      0.71     -0.48      1.82   2811.68      1.00
         beta[9]     -1.43      0.75     -1.40     -2.63     -0.21   2858.68      1.00
        beta[10]      0.33      0.71      0.33     -0.77      1.51   2198.65      1.00
        beta[11]      1.09      0.73      1.11     -0.23      2.18   2765.99      1.00
        beta[12]     -0.91      0.72     -0.91     -2.06      0.31   2586.53      1.00
        beta[13]      0.05      0.70      0.04     -1.16      1.12   2569.59      1.00
        beta[14]     -0.44      0.71     -0.44     -1.58      0.73   2626.09      1.00
        beta[15]      0.69      0.73      0.70     -0.45      1.88   2626.32      1.00
        beta[16]      0.98      0.74      0.98     -0.15      2.28   2282.86      1.00
        beta[17]     -2.54      0.77     -2.52     -3.82     -1.29   3347.56      1.00
        beta[18]      1.35      0.66      1.35      0.30      2.46   2638.17      1.00
        beta[19]      1.10      0.54      1.09      0.25      2.01   2428.37      1.00
          length      0.07      0.01      0.07      0.06      0.09   2321.67      1.00
           noise      0.33      0.03      0.33      0.29      0.38   2472.83      1.00

        Number of divergences: 0


.. note::
    Additional examples with code can be found in [`3 <hsgp-ref-3_>`__], [`4 <hsgp-ref-4_>`__] and [`5 <hsgp-ref-5_>`__].

**References:**

    1. .. _hsgp-ref-1:

       Solin, A., Särkkä, S. Hilbert space methods for reduced-rank Gaussian process regression.
       Stat Comput 30, 419-446 (2020).

    2. .. _hsgp-ref-2:

       Riutort-Mayol, G., Bürkner, PC., Andersen, M.R. et al. Practical Hilbert space
       approximate Bayesian Gaussian processes for probabilistic programming. Stat Comput 33, 17 (2023).

    3. .. _hsgp-ref-3:

       `Orduz, J., A Conceptual and Practical Introduction to Hilbert Space GPs Approximation Methods <https://juanitorduz.github.io/hsgp_intro>`_.

    4. .. _hsgp-ref-4:

       `Example: Hilbert space approximation for Gaussian processes <https://num.pyro.ai/en/stable/examples/hsgp.html>`_.

    5. .. _hsgp-ref-5:

       `Gelman, Vehtari, Simpson, et al., Bayesian workflow book - Birthdays <https://avehtari.github.io/casestudies/Birthdays/birthdays.html>`_.

.. note::
    The code of this module is based on the code of the example
    `Example: Hilbert space approximation for Gaussian processes <https://num.pyro.ai/en/stable/examples/hsgp.html>`_ by `Omar Sosa Rodríguez <https://github.com/omarfsosa>`_.

eigenindices
----------------
.. autofunction:: numpyro.contrib.hsgp.laplacian.eigenindices

sqrt_eigenvalues
----------------
.. autofunction:: numpyro.contrib.hsgp.laplacian.sqrt_eigenvalues

eigenfunctions
--------------
.. autofunction:: numpyro.contrib.hsgp.laplacian.eigenfunctions

eigenfunctions_periodic
-----------------------
.. autofunction:: numpyro.contrib.hsgp.laplacian.eigenfunctions_periodic

spectral_density_squared_exponential
------------------------------------
.. autofunction:: numpyro.contrib.hsgp.spectral_densities.spectral_density_squared_exponential

spectral_density_matern
-----------------------
.. autofunction:: numpyro.contrib.hsgp.spectral_densities.spectral_density_matern

diag_spectral_density_squared_exponential
-----------------------------------------
.. autofunction:: numpyro.contrib.hsgp.spectral_densities.diag_spectral_density_squared_exponential

diag_spectral_density_matern
----------------------------
.. autofunction:: numpyro.contrib.hsgp.spectral_densities.diag_spectral_density_matern

spectral_density_rational_quadratic
-----------------------------------
.. autofunction:: numpyro.contrib.hsgp.spectral_densities.spectral_density_rational_quadratic

diag_spectral_density_rational_quadratic
----------------------------------------
.. autofunction:: numpyro.contrib.hsgp.spectral_densities.diag_spectral_density_rational_quadratic

diag_spectral_density_periodic
------------------------------
.. autofunction:: numpyro.contrib.hsgp.spectral_densities.diag_spectral_density_periodic

hsgp_squared_exponential
------------------------
.. autofunction:: numpyro.contrib.hsgp.approximation.hsgp_squared_exponential

hsgp_matern
-----------
.. autofunction:: numpyro.contrib.hsgp.approximation.hsgp_matern

hsgp_rational_quadratic
-----------------------
.. autofunction:: numpyro.contrib.hsgp.approximation.hsgp_rational_quadratic

hsgp_periodic_non_centered
--------------------------
.. autofunction:: numpyro.contrib.hsgp.approximation.hsgp_periodic_non_centered


Incremental density computation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``numpyro.contrib.incremental`` compiles a model to a deterministic *density program*
(a jaxpr whose inputs are parameter/mutable values, latent site values and array-valued
model arguments, and whose outputs are the per-factor unsummed log densities) and
incrementalizes that program against typed *change descriptions*, following [1]. A :class:`~numpyro.contrib.incremental.Change` replaces
whole sites (``Change.dense``) or a rectangular block of plate elements
(``Change.sliced``); applying it re-executes only the equations the change reaches,
reading unchanged intermediate values from a cache, so that updating one element of a
plated site costs its Markov blanket rather than the whole model. The emitted program
is an ordinary JAX function and composes with ``jit``, ``vmap`` and ``grad``.

Parameter updates and compilation reuse
---------------------------------------

Parameter and mutable sites are runtime inputs, stored in
:class:`~numpyro.contrib.incremental.IncrementalState` separately from latent values
and cached intermediates. Continuous latent values are stored unconstrained in
``state.z``, while ``init``, ``Change.dense`` and ``Change.sliced`` accept constrained
target-space values by default (or unconstrained Euclidean values with
``unconstrained=True``); parameter values are supplied as model-site values. Parameters
remain fixed during incremental latent updates and cannot be targeted by ``Change``.

``init(..., param_map=None)`` uses the prototype parameters captured when the density
was constructed. ``resync(state, param_map=None)`` instead preserves ``state.params``.
After an optimizer changes parameters, pass the new mapping to ``resync`` to rebuild
parameter-dependent intermediates before performing another latent update. Replacing
``state.params`` alone would leave those intermediates stale.

For example, the new mapping below represents the result of an optimizer step:

.. doctest::

    >>> import jax.numpy as jnp
    >>> import numpyro
    >>> import numpyro.distributions as dist
    >>> from numpyro.contrib.incremental import IncrementalDensity
    >>> def model(data):
    ...     loc = numpyro.param("loc", jnp.zeros(()))
    ...     z = numpyro.sample("z", dist.Normal(loc, 1.0))
    ...     numpyro.sample("obs", dist.Normal(z, 1.0), obs=data)
    >>> data = jnp.asarray(0.5)
    >>> inc = IncrementalDensity(model, (data,))
    >>> params = dict(inc.init_params)
    >>> state = inc.init(model_args=(data,), param_map=params)
    >>> new_params = {"loc": params["loc"] + 0.1}
    >>> state = inc.resync(state, model_args=(data,), param_map=new_params)
    >>> state = inc.resync(state, model_args=(data,))  # Keeps new_params.

Construct ``IncrementalDensity`` once outside the training loop. It traces the model
once and retains incremental programs by change signature. Initialization and resync
use a reusable JIT cache evaluator: fresh values reuse compilation when input pytree
structures, shapes, dtypes and weak types match. Only derived numerical values are
refreshed; parameter inputs themselves are not entries in the numerical cache.

With ``cache="plan"``, register change signatures using ``plan`` or
``plan_site_changes`` before initialization. Expanding the cache plan invalidates the
cached programs and cache evaluator; resync existing states after expanding the plan.
Array-valued model arguments must be supplied again to initialization, resync and
incremental updates.

Kernel adapters
---------------

:class:`~numpyro.contrib.incremental.IncrementalMCMC` runs existing kernels as block
steps on the incremental density: ``HMC``/``NUTS``/``SA`` on continuous blocks (their
gradient flows only through the factors the block touches) and
:class:`~numpyro.contrib.incremental.DiscreteGibbs`, which drives the proposal
functions of :class:`~numpyro.infer.hmc_gibbs.DiscreteHMCGibbs` one plate element at a
time. ``IncrementalMCMC.from_kernel`` adapts a ``DiscreteHMCGibbs``, ``HMCGibbs``,
``HMC``, ``NUTS`` or ``SA`` instance directly::

    kernel = IncrementalMCMC.from_kernel(DiscreteHMCGibbs(NUTS(model)))
    mcmc = MCMC(kernel, num_warmup=500, num_samples=1000)
    mcmc.run(random.key(0), data)

Limitations: sites marked for parallel enumeration, subsampled plates and latent
``Delta`` sites are rejected; ``scan``/``cond``/``while`` and unknown primitives fall
back to dense recomputation (still exact); shapes are static, so open-universe moves
(births/deaths) must be expressed on fixed-capacity arrays.

**References:**

1. *Incremental Computation for Efficient Programmable Inference in Probabilistic
   Programs*, Fabian Zaiser et al., PACMPL 10 (PLDI), 2026.
   https://doi.org/10.1145/3808316

IncrementalDensity
------------------
.. autoclass:: numpyro.contrib.incremental.IncrementalDensity
    :members:
    :member-order: bysource

Change
------
.. autoclass:: numpyro.contrib.incremental.Change
    :members: dense, sliced, signature

IncrementalMCMC
---------------
.. autoclass:: numpyro.contrib.incremental.IncrementalMCMC
    :members: from_kernel
    :show-inheritance:

DiscreteGibbs
-------------
.. autoclass:: numpyro.contrib.incremental.DiscreteGibbs

RandomWalk
----------
.. autoclass:: numpyro.contrib.incremental.RandomWalk

GibbsFn
-------
.. autoclass:: numpyro.contrib.incremental.GibbsFn

trace_density
-------------
.. autofunction:: numpyro.contrib.incremental.trace_density

check_consistency
-----------------
.. autofunction:: numpyro.contrib.incremental.check_consistency


DensityProgram
--------------
.. autoclass:: numpyro.contrib.incremental.DensityProgram
    :members:

IncrementalState
----------------
.. autoclass:: numpyro.contrib.incremental.IncrementalState

IncrementalMCMCState
--------------------
.. autoclass:: numpyro.contrib.incremental.IncrementalMCMCState

Block
-----
.. autoclass:: numpyro.contrib.incremental.Block
    :members:

PotentialBlock
--------------
.. autoclass:: numpyro.contrib.incremental.PotentialBlock

Dense
-----
.. autoclass:: numpyro.contrib.incremental.Dense

Sliced
------
.. autoclass:: numpyro.contrib.incremental.Sliced

FactorMeta
----------
.. autoclass:: numpyro.contrib.incremental.FactorMeta

SiteMeta
--------
.. autoclass:: numpyro.contrib.incremental.SiteMeta

ParamMeta
---------
.. autoclass:: numpyro.contrib.incremental.density.ParamMeta

incrementalize
--------------
.. autofunction:: numpyro.contrib.incremental.incrementalize
