#include "common.h"

#ifdef GGML_METAL_HAS_TENSOR

constant bool FC_flash_attn_ext_tensor_has_mask  [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 0)]];
constant bool FC_flash_attn_ext_tensor_has_sinks [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 1)]];
constant bool FC_flash_attn_ext_tensor_has_bias  [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 2)]];
constant bool FC_flash_attn_ext_tensor_has_scap  [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 3)]];

// ref: https://arxiv.org/pdf/2307.08691.pdf
template<
    typename T,                                 // Q, K, V and P types
    typename T4,
    short DK,                                   // K head size
    short DV,                                   // V head size
    short Q   = OP_FLASH_ATTN_EXT_TENSOR_NQPSG, // queries per threadgroup
    short C   = OP_FLASH_ATTN_EXT_TENSOR_NCPSG, // cache items per threadgroup
    short NSG = OP_FLASH_ATTN_EXT_TENSOR_NSG>   // number of simd groups
kernel void kernel_flash_attn_ext_tensor(
        constant ggml_metal_kargs_flash_attn_ext & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * blk,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NT = NW*NSG;
    constexpr short NQ = Q/NSG;
    constexpr short NC = C/NW; // columns per thread

    static_assert(DK % 4 == 0,  "DK must be divisible by 4");
    static_assert(Q % NSG == 0, "Q must be divisible by NSG");
    static_assert(C % NW == 0,  "C must be divisible by NW");

    const int iq3 = tgpig[2];
    const int iq2 = tgpig[1];
    const int iq1 = tgpig[0]*Q;

    const short tiitg = sgitg*NW + tiisg;

    threadgroup T     * sq = (threadgroup T     *) shmem;       // [Q, DK] queries
    threadgroup float * ss = (threadgroup float *) (sq + Q*DK); // [Q, C]  scores
    threadgroup T     * sp = (threadgroup T     *) (ss + Q*C);  // [Q, C]  probabilities
    threadgroup float * sr = (threadgroup float *) (sp + Q*C);  // [Q]     per-row scale of O
    threadgroup int   * sf = (threadgroup int   *) (sr + Q);    // [1]     last iteration (ic0 + 1) that rescaled O

    q += iq1*args.nb01 + iq2*args.nb02 + iq3*args.nb03;

    {
        const int ikv2 = iq2/(args.ne02/args.ne_12_2);
        const int ikv3 = iq3/(args.ne03/args.ne_12_3);

        k += ikv2*args.nb12 + ikv3*args.nb13;
        v += ikv2*args.nb22 + ikv3*args.nb23;
    }

    // with softcap the scale is small (scale/softcap), so it is applied to the scores to keep the precision of Q
    const float qscale = FC_flash_attn_ext_tensor_has_scap ? 1.0f : args.scale;

    // load the queries, with the scale folded in
    for (int i = tiitg; i < Q*DK/4; i += NT) {
        const int j = i/(DK/4);

        float4 q4 = 0.0f;
        if (iq1 + j < args.ne01) {
            q4 = ((device const float4 *) (q + j*args.nb01))[i%(DK/4)];
        }

        ((threadgroup T4 *) sq)[i] = (T4) (q4*qscale);
    }

    device const half * pm[NQ];

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg;

        pm[jj] = (device const half *) (mask + (iq1 + j)*args.nb31 + (iq2%args.ne32)*args.nb32 + (iq3%args.ne33)*args.nb33);
    }

    {
        const int nblk1 = (args.ne01 + Q - 1)/Q;
        const int nblk0 = (args.ne11 + C - 1)/C;

        blk += (((iq3%args.ne33)*args.ne32 + (iq2%args.ne32))*nblk1 + iq1/Q)*nblk0;
    }

    float M[NQ];
    float S[NQ];

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        M[jj] = -FLT_MAX/2;
        S[jj] = 0.0f;
    }

    float slope = 1.0f;

    // ALiBi
    if (FC_flash_attn_ext_tensor_has_bias) {
        const short h = iq2;

        const float base = h < args.n_head_log2 ? args.m0 : args.m1;
        const short exph = h < args.n_head_log2 ? h + 1 : 2*(h - args.n_head_log2) + 1;

        slope = pow(base, exph);
    }

    const int sk = args.ns10;
    const int sv = args.ns20;

    auto tq = tensor(sq, dextents<int32_t, 2>(DK, Q));
    auto ts = tensor(ss, dextents<int32_t, 2>(C,  Q));
    auto tp = tensor(sp, dextents<int32_t, 2>(C,  Q));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(Q, C, DK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<NSG>> mm_qk;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(Q, DV, C, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm_pv;

    auto tv0 = tensor((device T *) v, dextents<int32_t, 2>(DV, C), array<int, 2>({1, sv}));

    // the O matrix from the paper
    auto co = mm_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();

    FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            co[i] = 0.0f;
        }
    }

    if (tiitg == 0) {
        sf[0] = 0;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // the host guarantees ne11 % C == 0
    for (int ic0 = 0, ic = 0; ic < args.ne11; ++ic0, ic += C) {
        char blk_cur = 1;

        if (FC_flash_attn_ext_tensor_has_mask) {
            blk_cur = blk[ic0];

            if (blk_cur == 0) {
                continue;
            }
        }

        // Q*K^T
        {
            auto tk = tensor((device T *) (k + (uint64_t) ic*args.nb11), dextents<int32_t, 2>(DK, C), array<int, 2>({1, sk}));

            mm_qk.run(tq, tk, ts);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // online softmax
        FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
            const short j = jj*NSG + sgitg;

            float s[NC];

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                s[ii] = ss[j*C + ii*NW + tiisg];
            }

            if (FC_flash_attn_ext_tensor_has_scap) {
                FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                    s[ii] = args.logit_softcap*precise::tanh(s[ii]*args.scale);
                }
            }

            if (FC_flash_attn_ext_tensor_has_mask && blk_cur != 2 && iq1 + j < args.ne31) {
                FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                    s[ii] += slope*(float) pm[jj][ic + ii*NW + tiisg];
                }
            }

            float m = M[jj];

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                m = max(m, s[ii]);
            }

            m = simd_max(m);

            // lazy rescaling: move the running max only when it grows by more than 8 (e^8 fits in half)
            float ms = 1.0f;

            if (m > M[jj] + 8.0f) {
                ms    = exp(M[jj] - m);
                M[jj] = m;

                if (tiisg == 0) {
                    sf[0] = ic0 + 1;
                }
            }

            float sum = 0.0f;

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                // the sum uses the same rounded values as P*V
                const T p = (T) exp(s[ii] - M[jj]);

                sp[j*C + ii*NW + tiisg] = p;

                sum += (float) p;
            }

            S[jj] = S[jj]*ms + simd_sum(sum);

            if (tiisg == 0) {
                sr[j] = ms;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = diag(ms)*O + P*V
        if (sf[0] == ic0 + 1) {
            FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) {
                    co[i] *= sr[co.get_multidimensional_index(i)[1]];
                }
            }
        }

        {
            auto tv = tensor((device T *) (v + (uint64_t) ic*args.nb21), dextents<int32_t, 2>(DV, C), array<int, 2>({1, sv}));

            mm_pv.run(tp, tv, co);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg;

        // the sink only adds to the denominator - its rescale of O is folded into the final scale
        float ms = 1.0f;

        if (FC_flash_attn_ext_tensor_has_sinks) {
            const float s = ((device const float *) sinks)[iq2];
            const float m = max(M[jj], s);

            ms = exp(M[jj] - m);

            S[jj] = S[jj]*ms + exp(s - m);
        }

        if (tiisg == 0) {
            sr[j] = S[jj] == 0.0f ? 0.0f : ms/S[jj];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            co[i] *= sr[co.get_multidimensional_index(i)[1]];
        }
    }

    // store to global memory - rows past ne01 are clipped by the tensor extents
    device float * pdst = (device float *) dst + ((uint64_t) iq3*args.ne2*args.ne1 + iq2 + (uint64_t) iq1*args.ne1)*DV;

    auto td = tensor(pdst, dextents<int32_t, 2>(DV, args.ne01 - iq1), array<int, 2>({1, args.ne1*DV}));

    co.store(td);
}

typedef decltype(kernel_flash_attn_ext_tensor<half, half4, 64, 64>) flash_attn_ext_tensor_t;

template [[host_name("kernel_flash_attn_ext_tensor_f16_dk64_dv64"  )]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 64,  64>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk128_dv128")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 128, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk192_dv128")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 192, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk256_dv256")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 256, 256>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk512_dv512")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 512, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk576_dv512")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 576, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;

template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk64_dv64"  )]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 64,  64>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk128_dv128")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 128, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk192_dv128")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 192, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk256_dv256")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 256, 256>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk512_dv512")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 512, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk576_dv512")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 576, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;

// same layout as block_q8_0
struct fa_sparse_block_q8_0 {
    half d;
    char qs[32];
};

static_assert(sizeof(fa_sparse_block_q8_0) == 34, "wrong q8_0 block size");

// gather the rows pidx[0 .. C - 1] of a [D, n_kv] cache view into threadgroup memory as [C, D] half,
// with zeros for the -1 padding entries of the index list
template<short C, short D, short NT>
inline void fa_sparse_gather_f16(
        threadgroup half * dst,
        device const char * src,
        uint64_t nb1,
        device const int * pidx,
        ushort tiitg) {
    constexpr short D4 = D/4;

    for (short i = tiitg; i < C*D4; i += NT) {
        const int i1 = pidx[i/D4];

        ((threadgroup half4 *) dst)[i] = i1 >= 0 ? ((device const half4 *) (src + (uint64_t) i1*nb1))[i%D4] : half4(0.0h);
    }
}

template<short C, short D, short NT>
inline void fa_sparse_gather_q8_0(
        threadgroup half * dst,
        device const char * src,
        uint64_t nb1,
        device const int * pidx,
        ushort tiitg) {
    constexpr short NB = D/32;

    for (short i = tiitg; i < C*NB; i += NT) {
        const int i1 = pidx[i/NB];

        threadgroup half4 * dst4 = (threadgroup half4 *) dst + 8*i;

        if (i1 >= 0) {
            device const fa_sparse_block_q8_0 * xb = (device const fa_sparse_block_q8_0 *) (src + (uint64_t) i1*nb1) + i%NB;
            device const packed_char4 * qs = (device const packed_char4 *) xb->qs;

            const float d = xb->d;

            FOR_UNROLL (short j = 0; j < 8; ++j) {
                dst4[j] = (half4) (float4(qs[j])*d);
            }
        } else {
            FOR_UNROLL (short j = 0; j < 8; ++j) {
                dst4[j] = half4(0.0h);
            }
        }
    }
}

// sparse attention over the per-row index lists that kernel_flash_attn_ext_vec_idx builds from the mask
//
// the query heads of a GQA group share the KV head and, with the mask broadcast over the heads (ne32 == 1),
// the index list - one threadgroup takes up to NR of these heads for one query row, so the heads form the
// rows of the matmul tiles, and the selected K and V rows are gathered into threadgroup memory once for all of them
template<
    void (*gather)(threadgroup half *, device const char *, uint64_t, device const int *, ushort),
    short DK,  // K head size
    short DV,  // V head size
    short NR,  // query heads per threadgroup
    short C,   // cache items per iteration
    short NSG> // number of simd groups
kernel void kernel_flash_attn_ext_sparse_tensor(
        constant ggml_metal_kargs_flash_attn_ext_vec & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * idx,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = NR/NSG; // softmax rows per simdgroup
    constexpr short NT = NW*NSG;

    static_assert(C == NW,       "each lane owns one score column");
    static_assert(DK == DV,      "K and V rows are gathered by the same function into the same buffer");
    static_assert(NR % NSG == 0, "NR must be divisible by NSG");

    const int iq1 = tgpig[0];
    const int iq3 = tgpig[2];

    // query heads per KV head, and groups of NR of them
    const int ng  = args.ne02/args.ne_12_2;
    const int nhg = (ng + NR - 1)/NR;

    const int ikv2 = tgpig[1]/nhg;
    const int ikv3 = iq3/(args.ne03/args.ne_12_3);

    const int ih0 = ikv2*ng + (tgpig[1]%nhg)*NR; // first query head
    const int nr  = min((int) NR, (ikv2 + 1)*ng - ih0);

    const short tiitg = sgitg*NW + tiisg;

    threadgroup half  * sq  = (threadgroup half  *) shmem;                   // [NR, DK] queries
    threadgroup half  * skv = (threadgroup half  *) (sq + NR*DK);            // [C, max(DK, DV)] gathered K, then V
    threadgroup float * ss  = (threadgroup float *) (skv + C*MAX(DK, DV));   // [NR, C] scores
    threadgroup half  * sp  = (threadgroup half  *) (ss + NR*C);             // [NR, C] probabilities
    threadgroup float * sr  = (threadgroup float *) (sp + NR*C);             // [NR]    per-row scale of O
    threadgroup int   * sf  = (threadgroup int   *) (sr + NR);               // [1]     last iteration (ic0 + 1) that rescaled O

    k += ikv2*args.nb12 + ikv3*args.nb13;
    v += ikv2*args.nb22 + ikv3*args.nb23;

    // with softcap the scale is small (scale/softcap), so it is applied to the scores to keep the precision of Q
    const float qscale = FC_flash_attn_ext_tensor_has_scap ? 1.0f : args.scale;

    // load the queries, with the scale folded in - the rows past nr are zero
    {
        device const char * q1 = q + iq1*args.nb01 + iq3*args.nb03;

        for (int i = tiitg; i < NR*DK/4; i += NT) {
            const int j = i/(DK/4);

            float4 q4 = 0.0f;
            if (j < nr) {
                q4 = ((device const float4 *) (q1 + (ih0 + j)*args.nb02))[i%(DK/4)];
            }

            ((threadgroup half4 *) sq)[i] = (half4) (q4*qscale);
        }
    }

    // the index list and the mask row of this query row (shared by all heads)
    device const int  * pidx = (device const int *) idx + ((int64_t) (iq3%args.ne33)*args.ne31 + iq1%args.ne31)*args.n_kv_max_padded;
    device const half * pm   = (device const half *) (mask + iq1*args.nb31 + (iq3%args.ne33)*args.nb33);

    float M[NQ];
    float S[NQ];
    float slope[NQ];

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        M[jj] = -FLT_MAX/2;
        S[jj] = 0.0f;
        slope[jj] = 1.0f;

        // ALiBi
        if (FC_flash_attn_ext_tensor_has_bias) {
            const int h = ih0 + jj*NSG + sgitg;

            const float base = h < args.n_head_log2 ? args.m0 : args.m1;
            const int   exph = h < args.n_head_log2 ? h + 1 : 2*(h - args.n_head_log2) + 1;

            slope[jj] = pow(base, exph);
        }
    }

    auto tq = tensor(sq,  dextents<int32_t, 2>(DK, NR));
    auto tk = tensor(skv, dextents<int32_t, 2>(DK, C));
    auto tv = tensor(skv, dextents<int32_t, 2>(DV, C));
    auto ts = tensor(ss,  dextents<int32_t, 2>(C,  NR));
    auto tp = tensor(sp,  dextents<int32_t, 2>(C,  NR));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NR, C, DK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<NSG>> mm_qk;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NR, DV, C, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm_pv;

    // the O matrix from the paper
    auto co = mm_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv), float>();

    FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            co[i] = 0.0f;
        }
    }

    if (tiitg == 0) {
        sf[0] = 0;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // the lists are compact, with the -1 padding at the end, so the loop stops at the first chunk that starts with padding
    for (int ic0 = 0, ic = 0; ic < args.n_kv_max_padded && pidx[ic] >= 0; ++ic0, ic += C) {
        gather(skv, k, args.nb11, pidx + ic, tiitg);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        mm_qk.run(tq, tk, ts);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // online softmax
        {
            const int i11 = pidx[ic + tiisg];

            // padding entries get a large negative score
            const float mv = i11 >= 0 ? (float) pm[i11] : -FLT_MAX/2;

            FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
                const short j = jj*NSG + sgitg;

                float s = ss[j*C + tiisg];

                if (FC_flash_attn_ext_tensor_has_scap) {
                    s = args.logit_softcap*precise::tanh(s*args.scale);
                }

                s += slope[jj]*mv;

                const float m = simd_max(max(M[jj], s));

                // lazy rescaling: move the running max only when it grows by more than 8 (e^8 fits in half)
                float ms = 1.0f;

                if (m > M[jj] + 8.0f) {
                    ms    = exp(M[jj] - m);
                    M[jj] = m;

                    if (tiisg == 0) {
                        sf[0] = ic0 + 1;
                    }
                }

                // the sum uses the same rounded values as P*V
                const half p = (half) exp(s - M[jj]);

                sp[j*C + tiisg] = p;

                S[jj] = S[jj]*ms + simd_sum((float) p);

                if (tiisg == 0) {
                    sr[j] = ms;
                }
            }
        }

        // the K rows are no longer needed
        gather(skv, v, args.nb21, pidx + ic, tiitg);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = diag(ms)*O + P*V
        if (sf[0] == ic0 + 1) {
            FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) {
                    co[i] *= sr[co.get_multidimensional_index(i)[1]];
                }
            }
        }

        mm_pv.run(tp, tv, co);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg;

        // the sink only adds to the denominator - its rescale of O is folded into the final scale
        float ms = 1.0f;

        if (FC_flash_attn_ext_tensor_has_sinks && j < nr) {
            const float s = ((device const float *) sinks)[ih0 + j];
            const float m = max(M[jj], s);

            ms = exp(M[jj] - m);

            S[jj] = S[jj]*ms + exp(s - m);
        }

        if (tiisg == 0) {
            sr[j] = S[jj] == 0.0f ? 0.0f : ms/S[jj];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            co[i] *= sr[co.get_multidimensional_index(i)[1]];
        }
    }

    // the heads ih0 .. ih0 + nr - 1 of the query row are consecutive rows of dst - the padding rows are clipped
    device float * pdst = (device float *) dst + ((uint64_t) iq3*args.ne2*args.ne1 + ih0 + (uint64_t) iq1*args.ne1)*DV;

    auto td = tensor(pdst, dextents<int32_t, 2>(DV, nr), array<int, 2>({1, DV}));

    co.store(td);
}

#define FA_SPARSE_TENSOR_ARGS(gather, DK, DV) \
    gather<OP_FLASH_ATTN_EXT_SPARSE_TENSOR_NCPSG, DK, OP_FLASH_ATTN_EXT_SPARSE_TENSOR_NSG*N_SIMDWIDTH>, DK, DV, \
    OP_FLASH_ATTN_EXT_SPARSE_TENSOR_NHPTG, OP_FLASH_ATTN_EXT_SPARSE_TENSOR_NCPSG, OP_FLASH_ATTN_EXT_SPARSE_TENSOR_NSG

typedef decltype(kernel_flash_attn_ext_sparse_tensor<FA_SPARSE_TENSOR_ARGS(fa_sparse_gather_f16, 128, 128)>) flash_attn_ext_sparse_tensor_t;

#define FA_SPARSE_TENSOR(name, gather, DK, DV) \
template [[host_name("kernel_flash_attn_ext_sparse_tensor_" name "_dk" #DK "_dv" #DV)]] \
kernel flash_attn_ext_sparse_tensor_t kernel_flash_attn_ext_sparse_tensor<FA_SPARSE_TENSOR_ARGS(gather, DK, DV)>;

FA_SPARSE_TENSOR("f16",  fa_sparse_gather_f16,  128, 128)
FA_SPARSE_TENSOR("f16",  fa_sparse_gather_f16,  256, 256)
FA_SPARSE_TENSOR("q8_0", fa_sparse_gather_q8_0, 128, 128)
FA_SPARSE_TENSOR("q8_0", fa_sparse_gather_q8_0, 256, 256)

#undef FA_SPARSE_TENSOR
#undef FA_SPARSE_TENSOR_ARGS

#endif // GGML_METAL_HAS_TENSOR
