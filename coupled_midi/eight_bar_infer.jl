# Native categorical belief propagation with structural zeros.
# Keep this worker separate from the archived playback/infer.jl runtime.
ENV["LOG_USING_RXINFER"] = "false"
ENV["CI"] = "true"
using JSON, RxInfer

struct ExactCategoricalProduct end
struct ExactCategoricalForm <: ReactiveMP.AbstractFormConstraint end

ReactiveMP.default_form_check_strategy(::ExactCategoricalForm) = ReactiveMP.FormConstraintCheckLast()
ReactiveMP.default_prod_constraint(::ExactCategoricalForm) = ExactCategoricalProduct()
ReactiveMP.constrain_form(::ExactCategoricalForm, distribution) = distribution

function exact_categorical(weights)
    mass = sum(weights)
    isfinite(mass) && mass > 0 || error("Impossible or invalid categorical message")
    return Categorical(weights ./ mass; check_args = false)
end

BayesBase.prod(::ExactCategoricalProduct, left::Categorical, right::Categorical) =
    exact_categorical(probvec(left) .* probvec(right))

# Same known-matrix factor as DiscreteTransition, without flooring zero weights.
struct ExactMatrixTransition end
@define_factor_node(node = ExactMatrixTransition, type = Stochastic, interfaces = [:out, :in, :a])

@define_message_update_rule(
    node = ExactMatrixTransition, target = :out,
    args = (m[:in]::Categorical, q[:a]::PointMass),
    body = (args) -> exact_categorical(mean(args.q[:a]) * probvec(args.m[:in])),
)

@define_message_update_rule(
    node = ExactMatrixTransition, target = :in,
    args = (q[:out]::PointMass, q[:a]::PointMass),
    body = (args) -> exact_categorical(transpose(mean(args.q[:a])) * mean(args.q[:out])),
)

@define_message_update_rule(
    node = ExactMatrixTransition, target = :in,
    args = (m[:out]::Categorical, q[:a]::PointMass),
    body = (args) -> exact_categorical(transpose(mean(args.q[:a])) * probvec(args.m[:out])),
)

@model function exact_tempo_chain(prior, transition, emissions, n, y)
    x[1] ~ Categorical(prior)
    for t in 2:n
        x[t] ~ ExactMatrixTransition(x[t-1], transition)
    end
    for i in 1:n
        y[i] ~ ExactMatrixTransition(x[i], emissions[i])
    end
end

@constraints function exact_tempo_constraints()
    q(x)::ExactCategoricalForm()
    μ(x)::ExactCategoricalForm()
end

function execute(packet)
    prior = Float64.(packet["prior"])
    transition = reduce(vcat, [permutedims(Float64.(row)) for row in packet["transition"]])
    rows = [Float64.(row) ./ 2 for row in packet["likelihoods"]]
    emissions = [permutedims(hcat(row, 1 .- row)) for row in rows]
    result = infer(
        model = exact_tempo_chain(prior = prior, transition = transition, emissions = emissions, n = length(rows)),
        data = (y = [[1.0, 0.0] for _ in rows],),
        constraints = exact_tempo_constraints(),
        returnvars = (x = KeepLast(),),
    )
    return (; posterior = probvec.(result.posteriors[:x]))
end

packet = JSON.parse(read(stdin, String))
results = [execute(model) for model in packet["models"]]
runtime = (; julia = string(VERSION), RxInfer = string(pkgversion(RxInfer)))
print(JSON.json((; runtime, results)))
