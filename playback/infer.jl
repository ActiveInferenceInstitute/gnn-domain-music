ENV["LOG_USING_RXINFER"] = "false"
ENV["CI"] = "true"
using JSON, Random, RxInfer

@model function bar_chain(prior, transition, emission, n, y)
    x[1] ~ Categorical(prior)
    for t in 2:n
        x[t] ~ DiscreteTransition(x[t-1], transition)
    end
    for i in 1:n
        y[i] ~ DiscreteTransition(x[i], emission[i])
    end
end

@model function bar_update(prior, emission, y)
    x ~ Categorical(prior)
    y ~ DiscreteTransition(x, emission)
end

dense(rows) = reduce(vcat, [permutedims(Float64.(row)) for row in rows])
draw(rng, probabilities) = rand(rng, Categorical(probabilities))

function native_filter(prior, transition, emissions, y)
    predicted = prior
    filtered = Vector{Vector{Float64}}()
    for (matrix, cue) in zip(emissions, y)
        result = infer(model=bar_update(prior=predicted, emission=matrix),
                       data=(y=cue,), returnvars=(x=KeepLast(),))
        belief = collect(probvec(result.posteriors[:x]))
        push!(filtered, belief)
        predicted = transition * belief
    end
    return filtered
end

function posterior_path(rng, transition, filtered)
    path = Vector{Int}(undef, length(filtered))
    path[end] = draw(rng, filtered[end])
    for i in (length(path)-1):-1:1
        masses = filtered[i] .* transition[path[i+1], :]
        path[i] = draw(rng, masses ./ sum(masses))
    end
    return path
end

function execute(input, rng, path_rng, details)
    p = Float64.(input["prior"])
    t = dense(input["transition"])
    e = dense(input["emission"])
    cues = input["cues"]
    if haskey(input, "likelihoods")
        # Virtual evidence uses a binary emission with the desired per-state
        # likelihood in the observed row, up to a shared factor of one half.
        rows = [Float64.(row) ./ 2 for row in input["likelihoods"]]
        emissions = [permutedims(hcat(row, 1 .- row)) for row in rows]
        y = [[1.0, 0.0] for _ in cues]
    else
        masked_emission = fill(1 / size(e, 1), size(e))
        emissions = [isnothing(cue) ? masked_emission : e for cue in cues]
        y = [[Float64(k == something(cue, 1)) for k in axes(e, 1)] for cue in cues]
    end
    result = infer(
        model=bar_chain(prior=p, transition=t, emission=emissions, n=length(cues)),
        data=(y=y,), returnvars=(x=KeepLast(),),
    )

    states = Vector{Int}(undef, length(cues))
    states[1] = draw(rng, p)
    for i in 2:length(cues)
        states[i] = draw(rng, t[:, states[i-1]])
    end
    samples = [draw(rng, e[:, state]) for state in states]
    base = (; posterior=probvec.(result.posteriors[:x]), states, samples)
    if !details
        return base
    end
    filter = native_filter(p, t, emissions, y)
    return (; base..., filtered=filter, sampled=posterior_path(path_rng, t, filter))
end

packet = JSON.parse(read(stdin, String))
rng = MersenneTwister(packet["seed"])
path_rng = MersenneTwister(xor(packet["seed"], 0x7d44))
results = [execute(model, rng, path_rng, get(packet, "details", false)) for model in packet["models"]]
runtime = (; julia=string(VERSION), RxInfer=string(pkgversion(RxInfer)))
print(JSON.json((; runtime, results)))
