use super::attempt::{job_params, verify_ticket};
use super::constant_tree::{Patch, Pattern, Tree, TreeBuilder, TAIL};
use super::{CpFp8HalfPrepInput, CpFp8PrepInput};
use anyhow::{ensure, Result};
use primitive_types::U256;
use std::{cell::RefCell, sync::Arc};
use zk_pow::v4::api::{
    plain_proof::PlainProofV4,
    prequant::BLOCK_SIZE,
    primitives::{BlockHeader, Hash256, IncompleteBlockHeader, Sides},
    proof_utils::operand_digest_fp10,
    public_params::{JobParams, PublicParams},
    verify::cppminer,
};

#[derive(PartialEq, Eq)]
struct Shape {
    key: Hash256,
    rows: u32,
    k: u32,
    tile: u32,
    poshalf: bool,
}
struct Planes {
    shape: Shape,
    values: Tree,
    scales: Tree,
    digest: Hash256,
    quant: cppminer::ConstantQuant,
}
thread_local! {
    static BASE_A: RefCell<Option<Arc<Planes>>> = const { RefCell::new(None) };
    static BASE_B: RefCell<Option<Arc<Planes>>> = const { RefCell::new(None) };
}

impl Planes {
    fn cached(
        shape: Shape,
        is_b: bool,
        params: &JobParams,
        builder: Option<&TreeBuilder>,
    ) -> Result<Arc<Self>> {
        let slot = if is_b { &BASE_B } else { &BASE_A };
        if let Some(hit) = slot.with_borrow(|s| s.as_ref().filter(|p| p.shape == shape).cloned()) {
            return Ok(hit);
        }
        let size = (shape.rows as usize)
            .checked_mul(shape.k as usize)
            .ok_or_else(|| anyhow::anyhow!("plane size overflow"))?;
        let pattern = if shape.poshalf {
            Pattern::PositiveHalf {
                k: shape.k as usize,
                second: is_b,
            }
        } else {
            Pattern::Zero
        };
        let quant = cppminer::constant_quant(
            shape.k as usize,
            params.common.device,
            params.common.r as usize,
            shape.poshalf,
        )?;
        let build = |bytes, pattern| match builder {
            Some(builder) => builder.build(shape.key, bytes, pattern),
            None => Ok(Tree::build(shape.key, bytes, pattern)),
        };
        let values = build(size, pattern)?;
        let scales = build(size / BLOCK_SIZE * 2, Pattern::UnitScales)?;
        let digest = operand_digest_fp10(&values.root(None), &scales.root(None), &shape.key);
        let planes = Arc::new(Self {
            shape,
            values,
            scales,
            digest,
            quant,
        });
        slot.set(Some(planes.clone()));
        Ok(planes)
    }
}

pub struct ConstantAttempt {
    a: Arc<Planes>,
    b: Arc<Planes>,
    patch: Patch,
    pub(crate) header: IncompleteBlockHeader,
    params: JobParams,
    public: PublicParams,
    bound: U256,
    override_target: bool,
    pub proof_bytes: Vec<u8>,
}

impl ConstantAttempt {
    pub fn prepare(
        header: IncompleteBlockHeader,
        parent: BlockHeader,
        target: Option<U256>,
        nonce: u64,
        m: u32,
        n: u32,
        k: u32,
        h: u32,
        w: u32,
        poshalf: bool,
        builder: Option<&TreeBuilder>,
    ) -> Result<(Self, CpFp8HalfPrepInput)> {
        ensure!(
            h != 0 && w != 0 && m >= h && n >= w,
            "matrix smaller than scan tile"
        );
        let committed_m = m
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("A row count overflow"))?;
        let (params, network_target) = job_params(&header, parent, committed_m, n, k, h, w)?;
        let keys = cppminer::commitment_keys(&header, &parent);
        let a = Planes::cached(
            Shape {
                key: keys.a,
                rows: committed_m,
                k,
                tile: h,
                poshalf,
            },
            false,
            &params,
            builder,
        )?;
        let b = Planes::cached(
            Shape {
                key: keys.b,
                rows: n,
                k,
                tile: w,
                poshalf,
            },
            true,
            &params,
            builder,
        )?;
        // Last 32 entries of the unscanned A row carry this attempt's entropy. The
        // preceding signal and all BF16 unit scales are shared by immutable base trees.
        let mut entropy = blake3::Hasher::new_keyed(&keys.a);
        entropy.update(b"CPPminer V4 unscanned A row");
        entropy.update(&nonce.to_le_bytes());
        let mut tail: [u8; TAIL] = *entropy.finalize().as_bytes();
        for code in &mut tail {
            *code &= 0x7f;
        }
        let patch = a.values.patch(tail);
        let digest_a =
            operand_digest_fp10(&a.values.root(Some(&patch)), &a.scales.root(None), &keys.a);
        let public = cppminer::dense_statement(
            params.clone(),
            Sides {
                a: digest_a,
                b: b.digest,
            },
        )?;
        let (line_keys, jackpot_key) = cppminer::constant_keys(&public, &header);
        let quant = a.quant;
        let bound = target
            .unwrap_or(network_target)
            .saturating_mul(U256::from(u64::from(h) * u64::from(w) * u64::from(k)));
        let mut bound_le = [0; 32];
        bound.to_little_endian(&mut bound_le);
        let input = CpFp8PrepInput {
            a_line_key: line_keys.a,
            b_line_key: line_keys.b,
            jackpot_key,
            bound_le,
            beta: quant.beta,
            scaled_rms: quant.rms,
            strip_threshold: quant.threshold,
            strip_exp: quant.exponent,
        };
        Ok((
            Self {
                a,
                b,
                patch,
                header,
                params,
                public,
                bound,
                override_target: target.is_some(),
                proof_bytes: Vec::new(),
            },
            CpFp8HalfPrepInput {
                base: input,
                signal_scale: quant.alpha,
            },
        ))
    }

    pub fn reference(
        &self,
        side: i32,
        first: u32,
        count: u32,
    ) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
        ensure!(
            (0..=1).contains(&side) && count > 0,
            "invalid row reference request"
        );
        let end = first
            .checked_add(count)
            .ok_or_else(|| anyhow::anyhow!("row range overflow"))?;
        ensure!(
            end <= if side == 1 {
                self.b.shape.rows
            } else {
                self.a.shape.rows - 1
            },
            "row reference outside scanned operand"
        );
        let (noise, packed) = cppminer::constant_reference(
            &self.public,
            &self.header,
            side == 1,
            &(first..end).collect::<Vec<_>>(),
            self.a.shape.poshalf,
        )?;
        Ok((noise.e, noise.f, packed))
    }

    fn opening(&self, row: u32, col: u32) -> Result<PlainProofV4> {
        let (h, w) = (self.a.shape.tile, self.b.shape.tile);
        let fits = |base: u32, width: u32, rows: u32| {
            base.is_multiple_of(width) && base.checked_add(width).is_some_and(|end| end <= rows)
        };
        ensure!(
            fits(row, h, self.a.shape.rows - 1) && fits(col, w, self.b.shape.rows),
            "unaligned or out-of-range tile ({row},{col})"
        );
        let k = self.a.shape.k as usize;
        let scale_stride = k / BLOCK_SIZE * 2;
        Ok(PlainProofV4 {
            job: self.params.clone(),
            ancestor_chain: vec![],
            moe_witness: None,
            values: Sides {
                a: self.a.values.opening(row, h, k, Some(&self.patch)),
                b: self.b.values.opening(col, w, k, None),
            },
            scales: Sides {
                a: self.a.scales.opening(row, h, scale_stride, None),
                b: self.b.scales.opening(col, w, scale_stride, None),
            },
        })
    }

    pub fn prove(&mut self, row: u32, col: u32, digest: &Hash256) -> Result<bool> {
        self.proof_bytes.clear();
        let proof = self.opening(row, col)?;
        verify_ticket(
            &self.header,
            proof,
            row,
            col,
            digest,
            self.bound,
            self.override_target,
            &mut self.proof_bytes,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attempt::mock_headers;
    use zk_pow::v4::api::verify::verify_plain_proof;

    #[test]
    fn complementary_half_signals_open_and_replay() {
        let (header, parent) = mock_headers();
        let prep = |nonce, positive| {
            ConstantAttempt::prepare(
                header,
                parent,
                Some(U256::MAX),
                nonce,
                48,
                64,
                1056,
                16,
                16,
                positive,
                None,
            )
            .unwrap()
        };
        let (zero, zm) = prep(0, false);
        let (mut half, hm) = prep(0, true);
        let (changed, cm) = prep(1, true);
        assert_ne!(zm.base.b_line_key, hm.base.b_line_key);
        assert_ne!(hm.base.a_line_key, cm.base.a_line_key);
        assert_eq!(hm.base.b_line_key, cm.base.b_line_key);
        assert!(Arc::ptr_eq(&changed.b, &half.b) && !Arc::ptr_eq(&zero.b, &half.b));
        assert!(hm.signal_scale.is_finite() && hm.signal_scale > 0.);
        assert!(half.opening(48, 0).is_err());
        for (side, second) in [(&half.a, false), (&half.b, true)] {
            let opening = side.values.opening(1, 1, 1056, None);
            let proof = &opening.proof;
            for (&i, bytes) in proof.leaf_indices.iter().zip(&proof.leaf_data) {
                for (j, &code) in bytes.iter().enumerate() {
                    assert_eq!(code, u8::from(((i * 1024 + j) % 1056 >= 528) == second));
                }
            }
        }
        let (row, col) = (16, 32);
        let (_, _, a) = half.reference(0, row, 16).unwrap();
        let (_, _, b) = half.reference(1, col, 16).unwrap();
        let msg = cppminer::b200_tile_message(&a, &b, 16, 16, 1056).unwrap();
        let mut digest = *blake3::keyed_hash(&hm.base.jackpot_key, &msg).as_bytes();
        assert!(half.prove(row, col, &digest).unwrap());
        let proof = PlainProofV4::from_bytes(&half.proof_bytes).unwrap();
        verify_plain_proof(&header, &proof, Some(0x207fffff)).unwrap();
        assert!(verify_plain_proof(&header, &proof, Some(0x03000001)).is_err());
        digest[0] ^= 1;
        assert!(half.prove(row, col, &digest).is_err());
    }

    /// cargo test --release admission_census -- --ignored --nocapture
    /// With a maximal target every digest qualifies. Each trial picks a
    /// deterministic tile independently of its digest, then runs the pinned
    /// verifier's complete policy diagnosis (including the summand census).
    #[test]
    #[ignore = "CPU-intensive full V4 admission census"]
    fn admission_census() {
        use std::collections::BTreeMap;
        use zk_pow::v4::api::verify::diagnose_jackpot_policy;
        let per_nonce =
            std::env::var("CP_FP8_CENSUS_TILES").map_or(8, |x| x.parse::<usize>().unwrap());
        assert!((1..=128).contains(&per_nonce));
        let mut samples = Vec::new();
        for poshalf in [false, true] {
            let mut gates = BTreeMap::new();
            let mut skips = Vec::new();
            for job in 0..4 {
                let (mut header, mut parent) = mock_headers();
                parent.incomplete.timestamp += job;
                header.prev_block = parent.block_hash();
                header.timestamp += job;
                for nonce in 0..4 {
                    let (a, meta) = ConstantAttempt::prepare(
                        header,
                        parent,
                        Some(U256::MAX),
                        nonce,
                        256,
                        512,
                        4096,
                        16,
                        16,
                        poshalf,
                        None,
                    )
                    .unwrap();
                    if job == 0 && nonce == 0 {
                        println!("poshalf={poshalf} alpha={} beta={} rms={} strip_threshold={} strip_exp={}",meta.signal_scale,meta.base.beta,meta.base.scaled_rms,meta.base.strip_threshold,meta.base.strip_exp);
                    }
                    for j in 0..per_nonce {
                        let tile = (j * 109 + nonce as usize * 83 + job as usize * 71) % 512;
                        let proof = a
                            .opening((tile / 32 * 16) as u32, (tile % 32 * 16) as u32)
                            .unwrap();
                        let report = diagnose_jackpot_policy(&header, &proof).unwrap();
                        let verdict = report.lines().next().unwrap();
                        *gates.entry(verdict.to_owned()).or_insert(0usize) += 1;
                        let skip = report
                            .split("skippable=")
                            .nth(1)
                            .unwrap()
                            .split_whitespace()
                            .next()
                            .unwrap()
                            .parse::<usize>()
                            .unwrap();
                        skips.push(skip);
                        if j == 0 && nonce == 0 && job == 0 {
                            println!("{report}");
                        }
                    }
                }
            }
            skips.sort_unstable();
            let pass = *gates.get("jackpot policy rejected (passed)").unwrap_or(&0);
            println!(
                "poshalf={poshalf} pass={pass}/{} skips min/median/max={}/{}/{} causes={gates:?}",
                skips.len(),
                skips[0],
                skips[skips.len() / 2],
                skips.last().unwrap()
            );
            samples.push(pass);
        }
        if per_nonce == 8 {
            assert_eq!(samples, [128, 128]);
        }
    }

    #[test]
    fn zero_signal_tickets_match_rust_replay_and_verify_the_original_header() {
        let (header, parent) = mock_headers();
        let prepare = |nonce, m, n, target| {
            let (attempt, meta) = ConstantAttempt::prepare(
                header, parent, target, nonce, m, n, 1024, 16, 128, false, None,
            )
            .unwrap();
            (attempt, meta.base)
        };
        let (mut first, meta) = prepare(3, 32, 256, None);
        let (second, next) = prepare(5, 32, 256, Some(U256::one()));
        assert!(Arc::ptr_eq(&first.a, &second.a) && Arc::ptr_eq(&first.b, &second.b));
        assert_eq!(meta.b_line_key, next.b_line_key);
        assert_ne!(meta.a_line_key, next.a_line_key);
        assert_ne!(meta.jackpot_key, next.jackpot_key);
        assert_ne!(meta.bound_le, next.bound_le);
        let (same, diff) = prepare(3, 32, 256, Some(U256::one()));
        assert_eq!(meta.a_line_key, diff.a_line_key);
        assert_eq!(meta.b_line_key, diff.b_line_key);
        assert_eq!(meta.jackpot_key, diff.jackpot_key);
        assert_eq!(
            first.a.values.root(Some(&first.patch)),
            same.a.values.root(Some(&same.patch))
        );
        let (reshape, _) = prepare(5, 16, 128, None);
        assert!(!Arc::ptr_eq(&first.a, &reshape.a) && !Arc::ptr_eq(&first.b, &reshape.b));
        assert!(first.prove(32, 0, &[0; 32]).is_err());
        let mut verified = false;
        for row in [0, 16] {
            let (_, _, a) = first.reference(0, row, 16).unwrap();
            for col in [0, 128] {
                let (_, _, b) = first.reference(1, col, 128).unwrap();
                let message = cppminer::b200_tile_message(&a, &b, 16, 128, 1024).unwrap();
                let digest = *blake3::keyed_hash(&meta.jackpot_key, &message).as_bytes();
                if first.prove(row, col, &digest).unwrap() {
                    let proof = PlainProofV4::from_bytes(&first.proof_bytes).unwrap();
                    assert_eq!(proof.job.operands.a.num_rows, 33);
                    assert_eq!(proof.job.operands.b.num_rows, 256);
                    verify_plain_proof(&header, &proof, None).unwrap();
                    assert!(verify_plain_proof(&header, &proof, Some(0x03000001)).is_err());
                    verified = true;
                    break;
                }
            }
            if verified {
                break;
            }
        }
        assert!(verified);
    }
}
