# Environment for the orbit refits

Recorded 2026-12-28 08:51 EST on Darwin arm64, 10 cores.

## Julia

- juliaup: Juliaup 1.24.0
- julia version 1.13.5
- Project: `plans/orbit_refits/jlenv` (Project.toml + Manifest.toml pin every version). Run scripts with `julia --project=plans/orbit_refits/jlenv --threads=4 ...`.

```
⌅ [336ed68f] CSV v0.10.17
  [13f3f980] CairoMakie v0.15.17
  [a93c6f00] DataFrames v1.8.3
⌃ [31c24e10] Distributions v0.25.127
  [f6369f11] ForwardDiff v1.5.1
  [f67ccb44] HDF5 v0.17.5
  [0f8b85d8] JSON3 v1.14.4 [deprecated]
  [be115224] MCMCDiagnosticTools v0.3.20
  [daf3887e] Octofitter v9.1.0
  [0eb8d820] Pigeons v0.4.11
  [fd6f9641] PlanetOrbits v1.1.0
  [276daf66] SpecialFunctions v2.9.2
  [2913bbd2] StatsBase v0.34.14
  [ade2ca70] Dates v1.11.0
  [37e2e46d] LinearAlgebra v1.13.0
  [9a3f8284] Random v1.11.0
```

## Python (orbitize!)

- venv: `.venv-orbit`, created from `/opt/homebrew/bin/python3.11` (Python 3.11.16). The project's main `.venv` was not touched.

```
astropy==8.0.3
astropy-iers-data==0.2026.12.28.0.32.20
dynesty==3.2.0
emcee==3.1.6
h5py==3.16.0
matplotlib==3.11.2
nautilus-sampler==1.0.6
numpy==2.4.6
orbitize==4.1.0
pandas==3.1.2
ptemcee_for_orbitize==1.1.0
scipy==1.17.1
```
