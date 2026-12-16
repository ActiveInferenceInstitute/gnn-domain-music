# One cold start per batch. No package management, observation file paths or output files.
ENV["CI"] = "true"
ENV["LOG_USING_RXINFER"] = "false"
ENV["JULIA_PKG_OFFLINE"] = "true"
VERSION == v"1.13.4" || error("This packet is qualified with Julia 1.13.4")
Base.active_project() == joinpath(@__DIR__, "Project.toml") || error("Use the supplied project")
prefs = Base.get_preferences(Base.UUID("86711068-29c9-4ff7-b620-ae75d7495b3d"))
for key in ("enable_using_rxinfer_telemetry", "automatic_session_sharing", "enable_session_logging", "share_source_code")
    get(prefs, key, nothing) === false || error("Expected $key=false before loading RxInfer")
end

using JSON
using RxInfer
pkgversion(RxInfer) == v"6.2.0" || error("RxInfer version mismatch")
pkgversion(JSON) == v"1.13.4" || error("JSON version mismatch")

# State transitions are column-stochastic, with row = next state.
# The result from the first graph is frozen before the second observation is supplied.
@model function first_step(initial, emission, y)
    x ~ Categorical(initial)
    y ~ DiscreteTransition(x, emission)
end

@model function two_steps(initial, transition, emission, y1, y2)
    x1 ~ Categorical(initial)
    y1 ~ DiscreteTransition(x1, emission)
    x2 ~ DiscreteTransition(x1, transition)
    y2 ~ DiscreteTransition(x2, emission)
end

dense(rows) = reduce(vcat, [permutedims(Float64.(row)) for row in rows])

function filter_case(item)
    prior = Float64.(item["prior"])
    a = dense(item["likelihood"])
    b = dense(item["transition"])
    obs = item["observations"]
    length(obs) in (1, 2) || error("Packet accepts one or two observations")
    size(a, 2) == length(prior) || error("Likelihood axis mismatch")
    size(b) == (length(prior), length(prior)) || error("Transition axis mismatch")
    for matrix in (reshape(prior, :, 1), a, b)
        all(v -> isfinite(v) && v >= 0, matrix) || error("Bad categorical mass")
        all(abs.(sum(matrix, dims=1) .- 1) .< 1e-13) || error("Expected normalized columns")
    end
    all(o -> o isa Int && 0 <= o < size(a, 1), obs) || error("Invalid observation")
    onehot(o) = [Float64(i == o + 1) for i in axes(a, 1)]
    result = infer(
        model=first_step(initial=prior, emission=a),
        data=(y=onehot(obs[1]),),
        returnvars=(x=KeepLast(),),
    )
    filtered = [collect(probvec(result.posteriors[:x]))]
    smoothed = copy(filtered)
    if length(obs) == 2
        joint = infer(
            model=two_steps(initial=prior, transition=b, emission=a),
            data=(y1=onehot(obs[1]), y2=onehot(obs[2])),
            returnvars=(x1=KeepLast(), x2=KeepLast()),
        )
        smoothed = [collect(probvec(joint.posteriors[var])) for var in (:x1, :x2)]
        push!(filtered, smoothed[2])
    end
    return (; generated_model=item["generated_model"], worker_posteriors=filtered, smoothed_posteriors=smoothed)
end

# Bernoulli factors for an exchangeable count have the binomial likelihood up to
# a constant independent of rate. Empty bins retain the unobserved prior.
@model function bernoulli_counts(observations, shape)
    rate ~ Beta(shape, shape)
    for i in eachindex(observations)
        observations[i] ~ Bernoulli(rate)
    end
end

function probability(successes, failures, shape)
    successes + failures == 0 && return Beta(shape, shape)
    data = vcat(ones(successes), zeros(failures))
    result = infer(
        model=bernoulli_counts(shape=shape),
        data=(observations=data,),
        returnvars=(rate=KeepLast(),),
    )
    return result.posteriors[:rate]
end

function fit_counts(item)
    w, l, t = (item[key] for key in ("wins", "losses", "ties"))
    all(x -> x isa Int && 0 <= x <= 512, (w, l, t)) || error("Bad counts")
    0 < w + l + t <= 512 || error("Bad sample size")
    shape = Float64(item["shape"])
    isfinite(shape) && shape > 0 || error("Invalid prior")
    d = probability(w + l, t, shape)
    q = probability(w, l, shape)
    p = [mean(d) * mean(q), 1 - mean(d), mean(d) * (1 - mean(q))]
    return (; study=item["study"], phase=item["phase"], decisive=collect(params(d)),
            conditional=collect(params(q)), predictive=p)
end

function main()
    batch = JSON.parse(read(stdin, String))
    runtime = (julia=string(VERSION), RxInfer=string(pkgversion(RxInfer)), JSON=string(pkgversion(JSON)))
    print(JSON.json((;runtime, results=map(fit_counts, batch["rows"]), filters=map(filter_case, batch["filters"]))))
end
main()
