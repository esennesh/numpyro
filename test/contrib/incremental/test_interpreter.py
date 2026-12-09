# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
from numpy.testing import assert_allclose
import pytest
from zoo import ZOO

import jax
import jax.numpy as jnp

import numpyro
from numpyro.contrib.incremental import Change, IncrementalDensity
import numpyro.contrib.incremental.incremental as incremental_module
import numpyro.distributions as dist

TOL = dict(rtol=1e-4, atol=1e-4)


def _random_changes(inc, rng, n):
    """A sequence of random single-element sliced and dense changes."""
    changes = []
    sites = list(inc.sites)
    for _ in range(n):
        name = sites[rng.randint(len(sites))]
        meta = inc.sites[name]
        k = meta.support_size or 5

        def draw(shape, discrete=meta.is_discrete, k=k):
            if discrete:
                return np.asarray(rng.randint(k, size=shape), dtype=np.int32)
            return np.asarray(rng.standard_normal(shape), dtype=np.float32)

        if meta.plates and rng.rand() < 0.7:
            # slice along a random non-empty subset of plates
            plates = [p for p, _ in meta.plates if rng.rand() < 0.7] or [
                meta.plates[0][0]
            ]
            axes = dict(meta.plates)
            index = {}
            shape = list(meta.shape)
            for p in plates:
                size = meta.shape[axes[p]]
                kk = rng.randint(1, min(size, 3) + 1)
                index[p] = rng.choice(size, size=kk, replace=False).astype(np.int32)
                shape[axes[p]] = kk
            changes.append(Change.sliced({name: draw(tuple(shape))}, index))
        else:
            changes.append(Change.dense({name: draw(meta.shape)}))
    return changes


def _check_state(inc, state, entry):
    fresh = inc.program.eval(state.params, state.z, entry.args, entry.kwargs)
    cached = inc.factor_values(state)
    for name in inc.program.factor_names:
        assert_allclose(cached[name], fresh[name], err_msg=name, **TOL)
    expected = sum(jnp.sum(v) for v in fresh.values())
    assert_allclose(state.total, expected, **TOL)


def test_random_change_sequences(zoo_entry):
    name, entry = zoo_entry
    inc = IncrementalDensity(entry.model, entry.args, entry.kwargs)
    state = inc.init(model_args=entry.args, model_kwargs=entry.kwargs)
    _check_state(inc, state, entry)
    rng = np.random.RandomState(1)
    for i, change in enumerate(_random_changes(inc, rng, 12)):
        old_total = state.total
        delta, new_state = inc.apply(state, change, entry.args, entry.kwargs)
        _check_state(inc, new_state, entry)
        assert_allclose(new_state.total - old_total, delta, **TOL)
        # apply_delta agrees with apply
        delta2, _ = inc.apply_delta(state, change, entry.args, entry.kwargs)
        assert_allclose(delta2, delta, **TOL)
        # Reject every third change: keep the old state.
        state = state if i % 3 == 2 else new_state


def test_apply_is_jittable_and_vmappable():
    entry = ZOO["gmm"]
    inc = IncrementalDensity(entry.model, entry.args, entry.kwargs)
    state = inc.init(model_args=entry.args)
    i = jnp.array([4])

    def delta_of(zi):
        return inc.apply_delta(
            state, Change.sliced({"z": zi}, {"data": i}), entry.args
        )[0]

    deltas = jax.jit(jax.vmap(delta_of))(jnp.arange(3)[:, None])
    expected = jnp.stack([delta_of(jnp.array([k])) for k in range(3)])
    assert_allclose(deltas, expected, **TOL)

    # jit over the whole apply with the change as a pytree argument
    f = jax.jit(lambda s, c: inc.apply(s, c, entry.args))
    delta, new_state = f(state, Change.sliced({"z": jnp.array([1])}, {"data": i}))
    _check_state(inc, new_state, entry)


EXPECTED_TAGS = {
    ("gmm", "z"): {
        "z": "Sliced",
        "obs": "Sliced",
        "mu": "Same",
        "w": "Same",
        "s": "Same",
        "_s_log_det": "Same",
        "_w_log_det": "Same",
    },
    # mu is plated, so the test slices one component: its own factor is sliced while
    # obs (gathered through z) must be recomputed densely.
    ("gmm", "mu"): {"mu": "Sliced", "obs": "Dense", "z": "Same", "w": "Same"},
    ("gmm", "w"): {"w": "Dense", "_w_log_det": "Dense", "z": "Dense", "obs": "Same"},
    ("nested", "b"): {"b": "Sliced", "obs": "Sliced", "a": "Same"},
    ("reparam", "s"): {"s": "Sliced", "_s_log_det": "Sliced", "obs": "Sliced"},
    # Bernoulli.log_prob goes through custom_jvp (xlogy) on the sliced path.
    ("determ", "z"): {"obs": "Sliced", "z": "Sliced", "mu": "Same"},
    ("discrete", "k"): {"k": "Sliced", "obs": "Sliced", "b": "Same", "p": "Same"},
    ("discrete", "b"): {"b": "Sliced", "obs": "Sliced", "k": "Same"},
    # x.sum() feeds tot: the reduce_sum delta rule keeps it O(1) but Dense.
    ("reduction", "x"): {"x": "Sliced", "obs": "Sliced", "tot": "Dense"},
    # batched cholesky / triangular_solve / diagonal gather stay sliced
    ("mvn_mixture", "z"): {"z": "Sliced", "obs": "Sliced", "mu": "Same", "cov": "Same"},
    # dot_general along a sliced free dim stays sliced
    ("matrix_product", "h"): {"h": "Sliced", "obs": "Sliced"},
    ("prebatched", "z"): {"obs": "Sliced", "z": "Sliced", "mu": "Same"},
    ("subsampled", "z"): {"obs": "Sliced", "z": "Sliced", "mu": "Same"},
    ("scaled", "mu"): {"obs": "Dense", "pen": "Dense", "mu": "Dense"},
    ("static_arg", "g"): {"g": "Sliced", "obs": "Sliced", "mu": "Same"},
}


@pytest.mark.parametrize("model_name, site", sorted(EXPECTED_TAGS))
def test_expected_tags(model_name, site):
    entry = ZOO[model_name]
    inc = IncrementalDensity(entry.model, entry.args, entry.kwargs)
    meta = inc.sites[site]
    if meta.plates:
        index = {p: 0 for p, _ in meta.plates}
        shape = list(meta.shape)
        for _, a in meta.plates:
            shape[a] = 1
        value = jnp.zeros(shape, dtype=meta.dtype)
        change = Change.sliced({site: value}, index)
    else:
        change = Change.dense({site: jnp.zeros(meta.shape, dtype=meta.dtype)})
    tags = inc.tags(change)
    for factor, kind in EXPECTED_TAGS[(model_name, site)].items():
        assert tags[factor] == kind, (factor, tags)


def test_hmm_falls_back_to_dense():
    entry = ZOO["hmm"]
    inc = IncrementalDensity(entry.model, entry.args, entry.kwargs)
    change = Change.sliced({"x": jnp.zeros(1)}, {0: 3})
    tags = inc.tags(change)
    assert tags["x"] == "Dense" and tags["y"] == "Dense"
    state = inc.init(model_args=entry.args)
    _, new_state = inc.apply(state, change, entry.args)
    _check_state(inc, new_state, entry)


@pytest.mark.parametrize("cache", ["all", "plan"])
def test_parameter_refresh(cache, monkeypatch):
    traces = []
    cache_traces = []
    record_cache = incremental_module.record_cache

    def counted_record_cache(*args):
        cache_traces.append(None)
        return record_cache(*args)

    monkeypatch.setattr(incremental_module, "record_cache", counted_record_cache)

    def model(data):
        traces.append(None)
        loc = numpyro.param("loc", jnp.zeros(()))
        scale = numpyro.param("scale", jnp.ones(()))
        with numpyro.plate("data", data.shape[0]):
            z = numpyro.sample("z", dist.Normal(loc, scale))
            numpyro.sample("obs", dist.Normal(z, scale), obs=data)

    data = jnp.arange(3.0)
    inc = IncrementalDensity(model, (data,), cache=cache)
    change = Change.sliced({"z": jnp.array([0.7])}, {"data": jnp.array([1])})
    inc.plan(change)
    initial_traces = len(traces)
    state = inc.init(model_args=(data,))
    compiled = inc._compile(change)
    apply = jax.jit(lambda s: inc.apply(s, change, (data,)))
    delta_only = jax.jit(lambda s: inc.apply_delta(s, change, (data,))[0])
    for loc in (0.2, 1.5):
        params = {
            "loc": jnp.asarray(loc, dtype=inc.init_params["loc"].dtype),
            "scale": jnp.asarray(1.3, dtype=inc.init_params["scale"].dtype),
        }
        state = inc.resync(state, model_args=(data,), param_map=params)
        assert_allclose(
            state.total,
            inc.program.log_density(params, state.z, (data,)),
            rtol=1e-5,
            atol=1e-5,
        )
        delta, updated = apply(state)
        expected = inc.program.log_density(params, updated.z, (data,))
        assert_allclose(delta, expected - state.total, rtol=1e-5, atol=1e-5)
        assert_allclose(delta_only(state), delta, rtol=1e-5, atol=1e-5)
        assert_allclose(updated.total, expected, rtol=1e-5, atol=1e-5)
        kept = inc.resync(updated, model_args=(data,))
        for name, value in params.items():
            assert_allclose(kept.params[name], value)
        assert_allclose(
            kept.total,
            inc.program.log_density(params, updated.z, (data,)),
            rtol=1e-5,
            atol=1e-5,
        )
        reset = inc.resync(updated, model_args=(data,), param_map=inc.init_params)
        for name, value in inc.init_params.items():
            assert_allclose(reset.params[name], value)
        assert_allclose(
            reset.total,
            inc.program.log_density(inc.init_params, updated.z, (data,)),
            rtol=1e-5,
            atol=1e-5,
        )
        assert inc._compile(change) is compiled
        input_ids = {inc.var_id(v) for v in inc.program.jaxpr.jaxpr.invars}
        assert not input_ids.intersection(state.cache)
        state = updated
    assert len(traces) == initial_traces
    assert len(cache_traces) == 1
