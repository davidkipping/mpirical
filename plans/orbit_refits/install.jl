using Pkg
Pkg.activate(@__DIR__() * "/jlenv")
Pkg.add(["Octofitter","Pigeons","Distributions","CSV","DataFrames","HDF5","MCMCDiagnosticTools","CairoMakie","PlanetOrbits","StatsBase","Dates","LinearAlgebra","Random"])
Pkg.precompile()
Pkg.status()
