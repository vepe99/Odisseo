---
title: "Odisseo: A Differentiable N-body Code for Gradient-Informed Galactic Dynamics"
tags:
  - Python
  - JAX
  - astronomy
  - astrophysics
  - galactic dynamics
  - stellar streams
  - N-body
  - simulation-based inference
authors:
  - name: Giuseppe Viterbo
    orcid: 0009-0001-1864-8476
    affiliation: "1,2"

  - name: René Pretsch
    orcid: 0009-0000-1108-5474
    affiliation: "2"

  - name: Tobias Buck
    orcid: 0000-0003-2027-399X
    affiliation: "1,2"

affiliations:
  - name:
      "Interdisciplinary Center for Scientific Computing (IWR), University of Heidelberg, Im Neuenheimer
      Feld 205, D-69120 Heidelberg, Germany"
    index: 1
  - name: "Universität Heidelberg, Zentrum für Astronomie, Institut für Theoretische Astrophysik, Albert-Ueberle-Straße 2, D-69120   Heidelberg, Germany"
    index: 2
date: 22 July 2025
bibliography: paper.bib
---

# Summary

N-body simulations, which model the interactions within a system of particles, are a fundamental tool in computational physics with widespread applications (e.g. planetary science, stellar cluster dynamics, cosmology, molecular dynamics). While `Odisseo` (Optimized Differentiable Integrator for Stellar Systems Evolution of Orbits) can be used in any context where an N-body simulation is useful, a key motivating application in galactic astrophysics is the study of stellar streams. Stellar streams are the fossilized remnants of dwarf galaxies and globular clusters that have been tidally disrupted by the gravitational potential of their host galaxy. These structures, observed as coherent filaments of stars in the Milky Way and other nearby galaxies, are powerful probes of astrophysics. Their morphology and kinematics encode detailed information about the host galaxy's gravitational field, making them ideal for mapping its shape. Furthermore, studying the properties of streams and their progenitors is key to unraveling the hierarchical assembly history of galaxies.

The standard workflow has involved running computationally expensive simulations, comparing their projected outputs to observational data via summary statistics, and then using statistical methods like MCMC to explore the vast parameter spaces. While successful, this approach loses information by compressing rich datasets into simple statistics, and struggles with the high-dimensional parameter spaces required by increasingly complex models. With `Odisseo` we aim to explore how the new paradigm of differentiable simulations and automatic differentiation can be adopted to challenge many-body problems.

# Statement of Need

Inspired by the work on differentiable particle-spray method for stellar streams simulation presented in @alvey:2024 and @nibauer:2024, with `Odisseo` we intend to offer a general purpose, highly modular, direct N-body simulator package that can be used for detailed inference pipelines by taking advantage of the full information present in the phase space. The main goal is to explore the joint posterior distribution of progenitor and external potential parameters in the context of galactic dynamics. As demonstrated by recent developments, a promising path for inverse modeling techniques lies in leveraging differentiable programming and modern simulation-based inference (SBI) techniques [@holzschuh:2024].

By providing a fully differentiable N-body simulator built on JAX [@jax:2018], `Odisseo` directly addresses the key bottlenecks of the standard inference pipeline (MCMC). Its differentiability allows for the direct use of simulation gradients to guide parameter inference, enabling a move from inefficient parameter searches to highly efficient, gradient-informed methods.

`Odisseo` is designed with open-source, community-driven development in mind, providing a robust and accessible foundation that can be extended with new physics models and numerical methods. The code philosophy and implementation are inspired by `astronomix` [@storcks_astronomix_2025],
a differentiable (magneto)hydrodynamics code written in JAX.

# State of the field

Many established direct N-body codes are already available, such as PeTar [@wang_petar_2020], `NBODY6++GPU` [@wang_nbody6gpu_2015], written in low-level languages like C and C++, provide state-of-the-art accuracy and performance. In this context, `Odisseo` prioritizes maintainability, readability, and accessibility for community developments with this high-level Python codebase, facilitating fast prototyping of ideas and allowing for novel techniques in computational physics to be integrated easily, such as end-to-end automatic differentiability (see below). 

# Software Design
\label{sec:software_design}
`Odisseo` is a Python package written in a purely functional style to integrate seamlessly with the JAX ecosystem. Its design philosophy is to provide a simple, flexible, and powerful tool for inference-focused N-body simulations. Key features include:

- **End-to-end differentiable**: The entire simulation pipeline is differentiable. The final state of the particles is differentiable with respect to the initial parameters, including initial conditions, total time of integration, particle masses, and parameters of the external potentials.

- **Modularity and extensibility**: The code is highly modular. The functional design allows for individual components---such as integrators, external potentials, or initial condition generators---to be easily swapped or extended by the user. This facilitates rapid prototyping and model testing.

- **JAX native and cross-platform**: Built entirely on JAX, `Odisseo` enables end-to-end Just-In-Time (JIT) compilation for high performance (`jax.jit`), automatic vectorization (`jax.vmap`, or `jax.lax.map` for limited hardware resources) for trivial parallelization, and automatic differentiation (`jax.grad`). This ensures high performance across diverse hardware, including CPUs, GPUs, and TPUs. 

- **External potentials**: `Odisseo` allows for the inclusion of arbitrary external potentials. This is essential for realistically modeling the tidal disruption of satellite systems in a Milky Way-like environment. It can be trivially generalized to physical settings where external potentials are important (e.g. molecular dynamics).

- **Direct acceleration**: The pairwise particle forces are exact, down to a softening length that is used to avoid numerical errors.

- **Unit conversion**: The conversion between physical and simulation units is handled with a simple `CodeUnits` class that wraps around Astropy functionality [@astropy:2022].

# Running a simulation

Four main components are needed to run a simulation:

- **Configuration**: it handles the shapes of the arrays in the simulations (e.g. number of particles, number of time steps) and all the components for which recompilation would be required if changed.

- **Parameters**: it contains the physical parameters with respect to which we can differentiate through the time stepping.

- **Initial conditions**: the initial state of the simulation, it contains the `positions` and `velocities` of all the particles. The `masses` are a separate array with the same length as the `initial conditions`.

- **Time integration**: the main function that performs the evolution of the particles' state.

Examples on how to set up different problems are presented in the [documentation](https://odisseo.readthedocs.io/en/latest/).

# Research Impact Statement

`Odisseo` has already demonstrated concrete research impact through peer-reviewed articles and active use in astrophysical research. The presentation paper was accepted at the Differentiable Systems and Scientific Machine Learning (DiffSciML) workshop at EurIPS 2025 [Copenhagen\; @viterboOdisseo:2025]. Moreover, the code was used to generate a realistic, simulation-based training set for the analysis of the GD-1 stellar stream [@viterboGD1:2025].

# AI usage disclosure

Generative AI was used to generate documentation and part of the code. The quality and correctness of AI was assessed by mock examples that compare to established dynamics code such as `gala` [@APW_Gala:2017], `galpy` [@Bovy:2015] and `galax` [@Starkman:2024].

# Acknowledgements

This project was made possible by funding from the Carl Zeiss Stiftung. 

# References
