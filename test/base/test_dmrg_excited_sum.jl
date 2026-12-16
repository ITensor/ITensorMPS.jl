using ITensorMPS: MPO, MPS, OpSum, ProjMPO_MPS, checkflux, dmrg, inner, nsite, position!,
    random_mps, set_nsite!, site_range, siteinds
using Random: MersenneTwister
using Test

@testset "Excited-state DMRG with a sum of MPOs" begin
    sites = siteinds("S=1/2", 4)
    fields, bonds = OpSum(), OpSum()
    for j in eachindex(sites)
        fields += Float64(j), "Sz", j
    end
    for j in 1:3
        bonds += 3.2, "Sz", j, "Sz", j + 1
    end
    # The four-site operator is diagonal, with distinct lowest three eigenvalues.
    energies = [-3.8, -3.4, -3.2]
    hs = [MPO(fields, sites), MPO(bonds, sites)]
    h = hs[1] + hs[2]
    initial = random_mps(MersenneTwister(432), sites; linkdims = 4)
    opts = (;
        nsweeps = 3, maxdim = 4, cutoff = 1.0e-12, noise = [1.0e-8, 0.0],
        eigsolve_krylovdim = 16, outputlevel = 0,
    )

    e0, ψ0 = dmrg(h, initial; opts...)
    e1, ψ1 = dmrg(h, [ψ0], initial; weight = 10.0, opts...)
    e2, ψ2 = dmrg(h, [ψ0, ψ1], initial; weight = 10.0, opts...)
    f0, ϕ0 = dmrg(hs, initial; opts...)
    f1, ϕ1 = dmrg(hs, [ϕ0], initial; weight = 10.0, opts...)
    f2, ϕ2 = dmrg(hs, [ϕ0, ϕ1], initial; weight = 10.0, opts...)
    @test [e0, e1, e2] ≈ energies atol = 1.0e-8
    @test [f0, f1, f2] ≈ energies atol = 1.0e-8
    for (ψ, ϕ) in zip((ψ0, ψ1, ψ2), (ϕ0, ϕ1, ϕ2))
        @test abs(inner(ψ, ϕ)) ≈ 1 atol = 1.0e-6
    end
    for (a, b) in ((ϕ0, ϕ1), (ϕ0, ϕ2), (ϕ1, ϕ2))
        @test abs(inner(a, b)) < 1.0e-6
    end
    @test first(dmrg(hs, [ϕ0], initial; opts...)) ≈ energies[2] atol = 1.0e-8
    shifted, state = dmrg(hs, [ϕ0], initial; weight = 0.1, opts...)
    @test shifted ≈ energies[1] + 0.1 atol = 1.0e-8
    @test abs(inner(ϕ0, state)) ≈ 1 atol = 1.0e-6

    qnsites = siteinds("S=1/2", 4; conserve_qns = true)
    reference = MPS(qnsites, ["Up", "Dn", "Up", "Dn"])
    projected =
        ProjMPO_MPS([MPO(fields, qnsites), MPO(bonds, qnsites)], [reference]; weight = 2.5)
    set_nsite!(projected, 3)
    position!(projected, reference, 1)
    @test projected.weight == 2.5
    @test nsite(projected) == 3
    @test site_range(projected) == 1:3
    @test isnothing(checkflux(projected))
end
