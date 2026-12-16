# Integrity check for the Julia package sources already present in the user's depot.
# Artifacts, system libraries and the active Julia executable are outside this check.
using Pkg
using TOML

Pkg.offline(true)
VERSION == v"1.13.4" || error("Expected Julia 1.13.4")
Base.active_project() == joinpath(@__DIR__, "Project.toml") || error("Use the supplied project")
deps = Pkg.dependencies()
pins = TOML.parsefile(joinpath(@__DIR__, "Manifest.toml"))["deps"]

function verify(deps, pins)
    sources = bundled = 0
    for (name, entries) in pins
        for pin in entries
            pkg = deps[Base.UUID(pin["uuid"])]
            pkg.name == name || error("Package identity drift for $name")
            if haskey(pin, "git-tree-sha1")
                expected = pin["git-tree-sha1"]
                pkg.tree_hash == expected || error("Unexpected package revision for $name")
                isdir(pkg.source) || error("Missing package source for $name")
                tree = bytes2hex(Pkg.GitTools.tree_hash(pkg.source))
                tree == expected || error("Local source drift for $name")
                sources += 1
            else
                Base.identify_package(name) === nothing ||
                    Base.identify_package(name).uuid == Base.UUID(pin["uuid"]) ||
                    error("Unexpected identity for $name")
                bundled += 1
            end
        end
    end
    sources + bundled == length(deps) || error("Unexpected dependency roster")
    println("Matched $sources package source trees and $bundled additional manifest identities.")
end

verify(deps, pins)

