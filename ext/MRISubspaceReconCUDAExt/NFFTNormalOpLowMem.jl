## ##########################################################################
# GPU implementation of decomposed Toeplitz trick
# Kernel stored as (Ncoeff*(Ncoeff+1)÷2, n_kmask_1x, 2^D) — packed upper triangular
#############################################################################

function MRISubspaceRecon.NFFTNormalOp(
    img_shape,
    Λ_decomp::CuArray{Tc,3},
    kmask_indcs::CuArray{<:Integer,1};
    cmaps=(1,)
    ) where {T <: Real, Tc <: Union{T, Complex{T}}}

    D = length(img_shape)
    Nshift = 2^D
    Ncoeff = (isqrt(8 * size(Λ_decomp, 1) + 1) - 1) ÷ 2
    @assert Ncoeff * (Ncoeff + 1) ÷ 2 == size(Λ_decomp, 1)
    @assert size(Λ_decomp, 3) == Nshift
    @assert length(kmask_indcs) == size(Λ_decomp, 2)
    @assert all(kmask_indcs .> 0)
    @assert all(kmask_indcs .<= prod(img_shape))

    # Buffers on NON-oversampled grid
    kL1 = CuArray{Complex{T}}(undef, img_shape..., Ncoeff)
    kL2 = CuArray{Complex{T}}(undef, img_shape..., Ncoeff)

    fftplan  = plan_fft!( kL1, 1:D)
    ifftplan = plan_ifft!(kL2, 1:D)

    # Precompute phase ramps on GPU
    phases = CuArray(MRISubspaceRecon._compute_linphases(img_shape, T))

    # Indexing into the upper triangular matrix
    ind_lookup = CuArray([j<=k ? j+k*(k-1)÷2 : k+j*(j-1)÷2 for j ∈ 1:Ncoeff, k ∈ 1:Ncoeff])

    # Configure thread/block layout for the kernel_mul_lowmem! kernel
    kL1_rs = reshape(kL1, :, Ncoeff)
    kernel = @cuda launch=false kernel_mul_lowmem!(kL1_rs, Λ_decomp, kL1_rs, kmask_indcs, ind_lookup, Int32(1))
    config = launch_configuration(kernel.fun)

    threads_x = min(config.threads ÷ Ncoeff, length(kmask_indcs))
    threads_y = min(config.threads ÷ threads_x, Ncoeff)
    threads = (threads_x, threads_y)
    blocks = cld.((length(kmask_indcs), Ncoeff), threads)

    A = MRISubspaceRecon._NFFTNormalOpLowMem(img_shape, Ncoeff, fftplan, ifftplan,
        Λ_decomp, kmask_indcs, kL1, kL2, cmaps, phases, ind_lookup, threads, blocks)

    return LinearOperator(
        Complex{T},
        prod(img_shape) * Ncoeff,
        prod(img_shape) * Ncoeff,
        true, true,
        (res, x, α, β) -> mul!(res, A, x, α, β),
        nothing,
        (res, x, α, β) -> mul!(res, A, x, α, β);
        S = typeof(similar(Λ_decomp, Complex{T}, 0))
    )
end

#############################################################################
# Direct kernel computation into decomposed packed shape (GPU)
#############################################################################

# Complex basis U → complex kernel
function MRISubspaceRecon.calculate_kernel_noncartesian_lowmem(img_shape, trj::AnyCuArray{T,3}, U::AnyCuArray{Tc};
    sample_mask=CUDA.ones(Bool, size(trj)[2:end]), verbose=false) where {T <: Real, Tc <: Complex{T}}

    img_shape_os = 2 .* img_shape
    D = length(img_shape)
    Nshift = 2^D

    # The masked trajectory is gathered and transformed *once* inside the helper and
    # shared between `calculate_kmask_indcs` and `set_points!`. Returning from the
    # helper also unroots that temporary before the kernel arrays are allocated.
    kmask_indcs_os, kmask_indcs_1x, map_1x_cpu, map_shift_cpu, nsamp_t, nfftplan =
        _lowmem_mask_and_plan(Complex{T}, img_shape, img_shape_os, trj, sample_mask)

    @assert sum(nsamp_t) > 0 "Sample_mask removes all samples, cannot compute kernel."

    n1x = length(kmask_indcs_1x)
    Ncoeff = size(U, 2)
    Npacked = Ncoeff * (Ncoeff + 1) ÷ 2

    Λ_decomp = CUDA.zeros(Complex{T}, Npacked, n1x, Nshift)

    map_1x_gpu = CuArray(Int32.(map_1x_cpu))
    map_shift_gpu = CuArray(Int32.(map_shift_cpu))
    kmask_indcs_os_gpu = CuArray(kmask_indcs_os)

    cumsum_nsamp = CUDA.zeros(eltype(nsamp_t), size(nsamp_t))
    cumsum_nsamp[2:end] = cumsum(nsamp_t[1:end-1])

    λ  = CuArray{Complex{T}}(undef, img_shape_os)
    λ2 = similar(λ)
    S = CuArray{Complex{T}}(undef, sum(nsamp_t))

    fftplan  = plan_fft(λ)

    threads_multiply, blocks_multiply, _, _ = launch_config_kernel(nsamp_t, kmask_indcs_os_gpu)

    n_os = length(kmask_indcs_os)
    max_threads = attribute(device(), CUDA.DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)
    scatter_threads = min(max_threads, n_os)
    scatter_blocks = cld(n_os, scatter_threads)

    verbose && println("calculating decomposed non-Cartesian kernel (complex, GPU)...")
    t = @elapsed CUDA.@sync for ic2 ∈ 1:Ncoeff, ic1 ∈ 1:Ncoeff
        if ic2 >= ic1
            @cuda threads=threads_multiply blocks=blocks_multiply multiply_basis_vectors!(S, U, nsamp_t, cumsum_nsamp, ic1, ic2)

            exec_type1!(λ2, nfftplan, vec(S))
            mul!(λ, fftplan, λ2)

            @cuda threads=scatter_threads blocks=scatter_blocks store_decomposed_kernel!(
                Λ_decomp, λ, kmask_indcs_os_gpu, map_1x_gpu, map_shift_gpu, Int32(ic1), Int32(ic2))
        end
    end
    verbose && println("time to compute kernel: t = $t s")

    return Λ_decomp, CuArray(kmask_indcs_1x)
end

# Real basis U → real kernel (half memory)
function MRISubspaceRecon.calculate_kernel_noncartesian_lowmem(img_shape, trj::AnyCuArray{T,3}, U::AnyCuArray{T};
    sample_mask=CUDA.ones(Bool, size(trj)[2:end]), verbose=false) where {T <: Real}

    img_shape_os = 2 .* img_shape
    D = length(img_shape)
    Nshift = 2^D

    # See the complex-U method above for why the points are derived in a helper.
    # `Tplan == T` selects the NUFFT plan specific to real inputs.
    kmask_indcs_os, kmask_indcs_1x, map_1x_cpu, map_shift_cpu, nsamp_t, nfftplan =
        _lowmem_mask_and_plan(T, img_shape, img_shape_os, trj, sample_mask)

    @assert sum(nsamp_t) > 0 "Sample_mask removes all samples, cannot compute kernel."

    n1x = length(kmask_indcs_1x)
    Ncoeff = size(U, 2)
    Npacked = Ncoeff * (Ncoeff + 1) ÷ 2

    Λ_decomp = CUDA.zeros(T, Npacked, n1x, Nshift)

    map_1x_gpu = CuArray(Int32.(map_1x_cpu))
    map_shift_gpu = CuArray(Int32.(map_shift_cpu))
    kmask_indcs_os_gpu = CuArray(kmask_indcs_os)

    cumsum_nsamp = CUDA.zeros(eltype(nsamp_t), size(nsamp_t))
    cumsum_nsamp[2:end] = cumsum(nsamp_t[1:end-1])

    λ  = CuArray{T}(undef, img_shape_os)
    λ2 = CuArray{Complex{T}}(undef, img_shape_os[1] ÷ 2 + 1, Base.tail(img_shape_os)...)
    S = CuArray{T}(undef, sum(nsamp_t))

    brfftplan = plan_brfft(λ2, img_shape_os[1])

    threads_multiply, blocks_multiply, _, _ = launch_config_kernel(nsamp_t, kmask_indcs_os_gpu)

    n_os = length(kmask_indcs_os)
    max_threads = attribute(device(), CUDA.DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)
    scatter_threads = min(max_threads, n_os)
    scatter_blocks = cld(n_os, scatter_threads)

    verbose && println("calculating decomposed non-Cartesian kernel (real, GPU)...")
    t = @elapsed CUDA.@sync for ic2 ∈ 1:Ncoeff, ic1 ∈ 1:Ncoeff
        if ic2 >= ic1
            @cuda threads=threads_multiply blocks=blocks_multiply multiply_basis_vectors!(S, U, nsamp_t, cumsum_nsamp, ic1, ic2)

            exec_type1!(λ2, nfftplan, vec(S))
            λ2 .= conj.(λ2)
            mul!(λ, brfftplan, λ2)

            @cuda threads=scatter_threads blocks=scatter_blocks store_decomposed_kernel!(
                Λ_decomp, λ, kmask_indcs_os_gpu, map_1x_gpu, map_shift_gpu, Int32(ic1), Int32(ic2))
        end
    end
    verbose && println("time to compute kernel: t = $t s")

    return Λ_decomp, CuArray(kmask_indcs_1x)
end

#############################################################################
# Mask computation helper
#############################################################################

"""
    _lowmem_mask_and_plan(Tplan, img_shape, img_shape_os, trj, sample_mask)
        -> (kmask_indcs_os, kmask_indcs_1x, map_1x, map_shift, nsamp_t, nfftplan)

Derive everything that depends on `sample_mask` for `calculate_kernel_noncartesian_lowmem`:
the oversampled/1× k-space masks, the scatter maps, the number of samples per
time frame, and the NUFFT plan.

The masked trajectory is gathered and converted to the NonuniformFFTs point
convention only **once** and shared between [`calculate_kmask_indcs`](@ref) and
`set_points!`. This mirrors `_kmask_and_plan` in `NFFTNormalOp.jl`, and lives in
its own function for the same reason: the transformed points are a large
temporary (`D * Nsamples` floats) that stays GC-rooted for as long as its frame
is alive. Returning from here is what makes it collectable *before* the caller
allocates `Λ_decomp`, `λ`, `λ2` and `S`.
"""
function _lowmem_mask_and_plan(::Type{Tplan}, img_shape, img_shape_os, trj::AnyCuArray{T,3}, sample_mask) where {Tplan, T}
    sample_idx = _sample_indices(sample_mask)
    pts = NonuniformFFTs._transform_point_convention.(_gather_points(trj, sample_idx))

    kmask_indcs_os, kmask_indcs_1x, map_1x, map_shift =
        _compute_lowmem_mask_gpu(img_shape, img_shape_os, trj; sample_mask, points=pts)

    nsamp_t = _nsamples_per_frame(sample_mask, sample_idx) # number of samples per time frame

    nfftplan = PlanNUFFT(Tplan, img_shape_os; backend=CUDABackend(), gpu_method=:shared_memory, gpu_batch_size=Val(200))
    set_points!(nfftplan, pts) # copies into plan-internal storage

    return kmask_indcs_os, kmask_indcs_1x, map_1x, map_shift, nsamp_t, nfftplan
end

function _compute_lowmem_mask_gpu(img_shape, img_shape_os, trj::AnyCuArray{T,3}; sample_mask, points=nothing) where {T}
    D = length(img_shape)
    # Reuse the caller's transformed points when available to avoid gathering the
    # masked trajectory a second time.
    kmask_indcs_os = Array(calculate_kmask_indcs(img_shape_os, trj; sample_mask, points))
    @assert all(kmask_indcs_os .> 0)
    @assert all(kmask_indcs_os .<= prod(img_shape_os))

    cidx_os = CartesianIndices(img_shape_os)
    lidx_img = LinearIndices(img_shape)

    # Downsample the oversampled mask to the 1x grid
    mask_indcs_1x = Set{Int}()
    for mask_idx_os in kmask_indcs_os
        coords_os = cidx_os[mask_idx_os]
        coords_1x = CartesianIndex(ntuple(d -> cld(coords_os[d], 2), D))
        push!(mask_indcs_1x, lidx_img[coords_1x])
    end
    kmask_indcs_1x = sort!(collect(mask_indcs_1x))

    map_1x = Vector{Int}(undef, length(kmask_indcs_os))
    map_shift = Vector{Int}(undef, length(kmask_indcs_os))

    # Build a helper lookup table from 1x mask index to its position in the 1x mask
    pos_lookup = Dict{Int,Int}()
    for (i, ki) in enumerate(kmask_indcs_1x)
        pos_lookup[ki] = i
    end

    for (os_mask_position, os_linear_index) in enumerate(kmask_indcs_os) # multi-threading results in slowdown
        os_coords = cidx_os[os_linear_index]

        # Convert each coordinate's parity (even/odd) into a phase-ramp index
        phase_ramp_index = 1
        for d in 1:D
            parity = mod(os_coords[d] - 1, 2)
            phase_ramp_index += parity * 2^(d - 1)
        end

        image_coords = CartesianIndex(ntuple(d -> cld(os_coords[d], 2), D))
        image_linear_index = lidx_img[image_coords]

        map_1x[os_mask_position] = pos_lookup[image_linear_index]
        map_shift[os_mask_position] = phase_ramp_index
    end

    return kmask_indcs_os, kmask_indcs_1x, map_1x, map_shift
end

#############################################################################
# CUDA scatter kernel — store into packed upper triangular
#############################################################################

function store_decomposed_kernel!(Λ_decomp, λ, kmask_indcs_os, map_1x, map_shift, ic1::Int32, ic2::Int32)
    ios = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if ios > length(kmask_indcs_os)
        return
    end

    i_1x = map_1x[ios]
    s = map_shift[ios]
    ind_packed = ic1 + ic2 * (ic2 - Int32(1)) ÷ Int32(2)
    @inbounds Λ_decomp[ind_packed, i_1x, s] = λ[kmask_indcs_os[ios]]
    return
end

#############################################################################
# mul! for GPU low-memory operator
#############################################################################

function LinearAlgebra.mul!(x::CuArray, S::MRISubspaceRecon._NFFTNormalOpLowMem, b, α, β)
    b = reshape(b, S.shape..., S.Ncoeff)
    if β == 0
        x .= 0
    else
        x .*= β
    end
    xr = reshape(x, S.shape..., S.Ncoeff)

    idx = CartesianIndices(S.shape)
    D = length(S.shape)
    Nshift = 2^D

    for cmap in S.cmaps
        for s in 1:Nshift
            phase_s = @view S.phases[idx, s]

            # 1) Multiply by phase and coil map
            S.kL1[idx, :] .= phase_s .* cmap .* b

            # 2) FFT on non-oversampled grid
            S.fftplan * S.kL1

            # 3) Apply packed kernel
            kL1_rs = reshape(S.kL1, :, S.Ncoeff)
            kL2_rs = reshape(S.kL2, :, S.Ncoeff)
            fill!(S.kL2, 0)
            @cuda threads=S.threads blocks=S.blocks kernel_mul_lowmem!(
                kL2_rs, S.Λ_decomp, kL1_rs, S.kmask_indcs, S.ind_lookup, Int32(s))

            # 4) IFFT on non-oversampled grid
            S.ifftplan * S.kL2

            # 5) Accumulate with conjugate phase and coil map
            @views xr .+= α .* conj.(cmap) .* conj.(phase_s) .* S.kL2[idx, :]
        end
    end
    return x
end

#############################################################################
# CUDA kernel for packed decomposed kernel multiply
#############################################################################

# Complex kernel: Hermitian unpacking
function kernel_mul_lowmem!(kL2_rs, Λ_decomp::CuDeviceArray{Tc,3}, kL1_rs, kmask_indcs, ind_lookup, s::Int32) where {Tc <: Complex}
    ik  = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    ic1 = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if ik <= length(kmask_indcs) && ic1 <= size(kL2_rs, 2)
        ind = kmask_indcs[ik]
        acc = zero(eltype(kL2_rs))

        @inbounds for ic2 in axes(ind_lookup, 2)
            if ic1 <= ic2
                ip = ind_lookup[ic1, ic2]
                acc += Λ_decomp[ip, ik, s] * kL1_rs[ind, ic2]
            else
                ip = ind_lookup[ic2, ic1]
                acc += conj(Λ_decomp[ip, ik, s]) * kL1_rs[ind, ic2]
            end
        end

        kL2_rs[ind, ic1] = acc
    end
    return
end

# Real kernel: symmetric unpacking
function kernel_mul_lowmem!(kL2_rs, Λ_decomp::CuDeviceArray{T,3}, kL1_rs, kmask_indcs, ind_lookup, s::Int32) where {T <: Real}
    ik  = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    ic1 = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if ik <= length(kmask_indcs) && ic1 <= size(kL2_rs, 2)
        ind = kmask_indcs[ik]
        acc = zero(eltype(kL2_rs))

        @inbounds for ic2 in axes(ind_lookup, 2)
            ip = ind_lookup[ic1, ic2]
            acc += Λ_decomp[ip, ik, s] * kL1_rs[ind, ic2]
        end

        kL2_rs[ind, ic1] = acc
    end
    return
end
