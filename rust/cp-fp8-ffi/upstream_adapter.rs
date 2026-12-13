//! Adapter compiled inside the pinned verifier so the miner can reuse its
//! crate-private transcript, quantization, ticket extraction and policy.
use crate::v4::api::{
    jackpot_policy::JackpotPolicy,
    layout::lane_assignment,
    noise::{OperandNoise, sample_noise},
    plain_proof::PlainProofV4,
    prequant::{BLOCK_SIZE, exact_norms},
    primitives::{BlockHeader, Hash256, IncompleteBlockHeader, Sides},
    public_params::{Device, JackpotStatement, JobParams, PublicParams},
    quantization::Fp8E4M3Quant,
    transcript,
    utils::xor_fold_extract,
};
use anyhow::Result;

pub fn commitment_keys(header: &IncompleteBlockHeader, parent: &BlockHeader) -> Sides<Hash256> {
    Sides {
        a: transcript::key_a(header),
        b: transcript::key_b(parent),
    }
}

pub fn dense_statement(job: JobParams, digests: Sides<Hash256>) -> Result<PublicParams> {
    PublicParams::try_new(
        job,
        JackpotStatement {
            tile_bases: Sides { a: 0, b: 0 },
            hash_jackpot: [0; 32],
            hash_a: digests.a,
            hash_b: digests.b,
        },
        None,
    )
}

fn quantize(
    public: &PublicParams,
    codes: &[i8],
    scales: &[u16],
    noise: &OperandNoise,
) -> Result<Vec<u8>> {
    let k = public.common_dim() as usize;
    let norms = exact_norms(codes, scales, codes.len() / k, k, BLOCK_SIZE)?;
    Ok(Fp8E4M3Quant::new(public.common().device)
        .noisy_quantize(codes, scales, noise, &norms)?
        .noised_part)
}

/// Both F bases and B's E lines use seedB. Return F_A along with the packed B so
/// subsequent attempts need only regenerate E_A from the new A commitment.
pub fn prepare_b(
    public: &PublicParams,
    header: &IncompleteBlockHeader,
    codes: &[i8],
    scales: &[u16],
) -> Result<(Vec<u8>, Vec<u8>)> {
    let b_rows: Vec<_> = (0..public.n()).collect();
    let noise = sample_noise(
        public.common_dim() as usize,
        public.rank() as u16,
        public.noise_seeds(header),
        &[],
        &b_rows,
    );
    Ok((quantize(public, codes, scales, &noise.b)?, noise.a.f))
}

pub fn prepare_a(
    public: &PublicParams,
    header: &IncompleteBlockHeader,
    codes: &[i8],
    scales: &[u16],
    a_basis: &[u8],
) -> Result<(Vec<u8>, Hash256)> {
    let rows: Vec<_> = (0..public.m()).collect();
    let seeds = public.noise_seeds(header);
    let jackpot_key = transcript::jackpot_key(&seeds.a);
    // Asking for zero F lines draws only E_A from the canonical sampler.
    let mut noise = sample_noise(0, public.rank() as u16, seeds, &rows, &[]).a;
    noise.f.extend_from_slice(a_basis);
    Ok((quantize(public, codes, scales, &noise)?, jackpot_key))
}

/// Reopens the four original Merkle planes and evaluates the verifier's policy.
/// Independently replay rejected tiles too, so even their GPU digest is checked.
pub fn inspect_ticket(
    header: &IncompleteBlockHeader,
    proof: &PlainProofV4,
) -> Result<(Hash256, bool)> {
    let (params, a, b) = super::prepare_policy_inputs(header, proof)?;
    let (h, w, k) = (
        params.h() as usize,
        params.w() as usize,
        params.common_dim() as usize,
    );
    let device = params.common().device;
    let message = JackpotPolicy::for_device(device).evaluate(&a, &b, k, h, w)?;
    let admissible = message.is_some();
    let message = match message {
        Some(message) => message,
        None => {
            let acc =
                device.matmul_fp8(&a.built.noised_part, &b.built.noised_part, None, h, w, k)?;
            xor_fold_extract(&acc, &lane_assignment(h, w))
        }
    };
    Ok((
        transcript::compute_jackpot_ticket(&params.noise_seeds(header).a, &message).jackpot,
        admissible,
    ))
}

/// Reference for an already-prepared tile, for miner differential tests.
pub fn b200_tile_message(a: &[u8], b: &[u8], h: usize, w: usize, k: usize) -> Result<[u8; 64]> {
    let acc = Device::B200.matmul_fp8(a, b, None, h, w, k)?;
    Ok(xor_fold_extract(&acc, &lane_assignment(h, w)))
}

pub fn constant_keys(
    public: &PublicParams,
    header: &IncompleteBlockHeader,
) -> (Sides<Hash256>, Hash256) {
    let seeds = public.noise_seeds(header);
    let key = |seed| transcript::subkey(transcript::LABEL_NOISE_LINE, Some(seed));
    let line_keys = Sides {
        a: key(&seeds.a),
        b: key(&seeds.b),
    };
    (line_keys, transcript::jackpot_key(&seeds.a))
}

#[derive(Clone, Copy)]
pub struct ConstantQuant {
    pub alpha: f32,
    pub beta: f32,
    pub rms: f32,
    pub threshold: u8,
    pub exponent: u8,
}

/// Norms are identical across all scanned rows and both sides. Derive once
/// per geometry using the verifier's exact norm, BF16 arithmetic, and strip.
pub fn constant_quant(
    k: usize,
    device: Device,
    rank: usize,
    poshalf: bool,
) -> Result<ConstantQuant> {
    use crate::v4::api::dtype::{bf16_to_f32, f32_biased_exponent, f32_to_bf16, f32_to_fp8_e4m3};
    use crate::v4::api::quantization::{DOWNSCALING_OFFSET, NORM_FLOOR};
    use crate::v4::api::utils::{E4M3_EXPONENT_BIAS, downscale_g};
    let floor = f32_to_bf16(NORM_FLOOR)?;
    let (l2, linf) = if poshalf {
        let mut row = vec![0; k];
        row[..k / 2].fill(1);
        exact_norms(&row, &vec![0x3f80; k / BLOCK_SIZE], 1, k, BLOCK_SIZE)?[0]
    } else {
        (floor, floor)
    };
    let (alpha, beta) = Fp8E4M3Quant::new(device).derive_row_scales(l2, linf, rank)?;
    let rms = bf16_to_f32(alpha) * bf16_to_f32(l2);
    let threshold = f32_to_fp8_e4m3(downscale_g(&[rms], device)[0] * rms)?;
    let exp =
        (f32_biased_exponent(rms) as i32 - 127 - DOWNSCALING_OFFSET + E4M3_EXPONENT_BIAS) as u8;
    Ok(ConstantQuant {
        alpha: bf16_to_f32(alpha),
        beta: bf16_to_f32(beta),
        rms,
        threshold,
        exponent: exp,
    })
}

/// Oracle for testing the CUDA line generation and zero-signal quantization.
pub fn constant_reference(
    public: &PublicParams,
    header: &IncompleteBlockHeader,
    is_b: bool,
    rows: &[u32],
    poshalf: bool,
) -> Result<(OperandNoise, Vec<u8>)> {
    let k = public.common_dim() as usize;
    let rank = public.rank() as u16;
    let sampled = if is_b {
        sample_noise(k, rank, public.noise_seeds(header), &[], rows).b
    } else {
        sample_noise(k, rank, public.noise_seeds(header), rows, &[]).a
    };
    let n = rows.len() * k;
    let mut codes = vec![0; n];
    if poshalf {
        for row in codes.chunks_exact_mut(k) {
            let (first, second) = row.split_at_mut(k / 2);
            (if is_b { second } else { first }).fill(1);
        }
    }
    let packed = quantize(public, &codes, &vec![0x3f80; n / BLOCK_SIZE], &sampled)?;
    Ok((sampled, packed))
}
