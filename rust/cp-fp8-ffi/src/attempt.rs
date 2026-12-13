use anyhow::{ensure, Result};
use pearl_blake3::MerkleTree;
use primitive_types::U256;
use std::{cell::RefCell, sync::Arc};
use zk_pow::v2::ffi::plain_proof::MatrixMerkleProof;
use zk_pow::v4::api::{
    plain_proof::PlainProofV4,
    prequant::BLOCK_SIZE,
    primitives::{BlockHeader, Hash256, IncompleteBlockHeader, Sides},
    proof_utils::{nbits_to_difficulty, operand_digest_fp10},
    public_params::{CommonParams, Device, HashId, JobParams, OperandParams, Quant},
    verify::{cppminer, verify_plain_proof},
};

pub(super) const HASH: HashId = HashId::Blake3Chunk1024;

struct Planes {
    values: MerkleTree,
    scales: MerkleTree,
}

struct Operand {
    codes: Vec<i8>,
    scales: Vec<u16>,
    planes: Planes,
}

impl Operand {
    // A changes per nonce. B is stable for the parent, as are its opening key and noise.
    // The value distribution and BF16 unit scales follow the upstream dense CPU miner.
    fn generate(rows: u32, k: u32, key: Hash256, nonce: u64) -> Result<Self> {
        let count = (rows as usize)
            .checked_mul(k as usize)
            .ok_or_else(|| anyhow::anyhow!("operand size overflow"))?;
        let mut generator = blake3::Hasher::new_keyed(&key);
        generator.update(b"CPPminer dense prequant values");
        generator.update(&nonce.to_le_bytes());
        let mut stream = generator.finalize_xof();
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(count)?;
        bytes.resize(count, 0);
        let mut scratch = [0u8; 8192];
        for output in bytes.chunks_mut(scratch.len() / 2) {
            let random = &mut scratch[..2 * output.len()];
            stream.fill(random);
            for (value, pair) in output.iter_mut().zip(random.chunks_exact(2)) {
                *value = (i16::from(pair[0] & 127) + i16::from(pair[1] & 127) - 127) as i8 as u8;
            }
        }
        let scales = vec![0x3f80u16; count / BLOCK_SIZE];
        let scale_bytes: Vec<_> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tree = |data: &[u8]| MerkleTree::with_chunk_len(&HASH.pad(data), key, HASH.chunk_len());
        let planes = Planes {
            values: tree(&bytes)?,
            scales: tree(&scale_bytes)?,
        };
        Ok(Self {
            codes: bytes.into_iter().map(|b| b as i8).collect(),
            scales,
            planes,
        })
    }
}

impl Planes {
    fn digest(&self, key: &Hash256) -> Hash256 {
        operand_digest_fp10(&self.values.root(), &self.scales.root(), key)
    }

    fn opening(tree: &MerkleTree, base: u32, rows: u32, stride: usize) -> MatrixMerkleProof {
        let start = base as usize;
        let end = start + rows as usize;
        let chunk = HASH.chunk_len();
        let leaves: Vec<_> = (start * stride / chunk..(end * stride).div_ceil(chunk)).collect();
        MatrixMerkleProof {
            proof: tree.get_multileaf_proof(&leaves),
            row_indices: (start..end).collect(),
        }
    }
}

struct PreparedOperand {
    bytes: Vec<u8>,
    planes: Planes,
}

// keyB commits to the full parent header. The other fields encode every variable
// in the dense B transcript (pB), including the device, quantizer and tile width.
#[derive(PartialEq, Eq)]
struct BKey {
    opening_key: Hash256,
    common: CommonParams,
    operand: OperandParams,
}

struct CachedB {
    key: BKey,
    digest: Hash256,
    operand: PreparedOperand,
    a_basis: Vec<u8>,
}

thread_local! {
    static B_CACHE: RefCell<Option<Arc<CachedB>>> = const { RefCell::new(None) };
}

impl CachedB {
    fn for_job(
        params: &JobParams,
        header: &IncompleteBlockHeader,
        opening_key: Hash256,
    ) -> Result<Arc<Self>> {
        let key = BKey {
            opening_key,
            common: params.common,
            operand: params.operands.b.clone(),
        };
        if let Some(hit) =
            B_CACHE.with_borrow(|slot| slot.as_ref().filter(|b| b.key == key).cloned())
        {
            return Ok(hit);
        }
        let b = Operand::generate(key.operand.num_rows, key.common.k, opening_key, 0)?;
        let digest = b.planes.digest(&opening_key);
        // seedB and F_A have no dependency on A's digest or the proposed header.
        let public = cppminer::dense_statement(
            params.clone(),
            Sides {
                a: [0; 32],
                b: digest,
            },
        )?;
        let (bytes, a_basis) = cppminer::prepare_b(&public, header, &b.codes, &b.scales)?;
        let result = Arc::new(Self {
            key,
            digest,
            a_basis,
            operand: PreparedOperand {
                bytes,
                planes: b.planes,
            },
        });
        B_CACHE.set(Some(Arc::clone(&result)));
        Ok(result)
    }
}

pub struct Attempt {
    a: PreparedOperand,
    b: Arc<CachedB>,
    pub jackpot_key: Hash256,
    pub bound: U256,
    header: IncompleteBlockHeader,
    params: JobParams,
    override_target: bool,
    pub proof_bytes: Vec<u8>,
}

pub fn mock_headers() -> (IncompleteBlockHeader, BlockHeader) {
    let parent = BlockHeader::default();
    (
        IncompleteBlockHeader {
            prev_block: parent.block_hash(),
            nbits: 0x1e0fffff,
            ..Default::default()
        },
        parent,
    )
}

pub(super) fn job_params(
    header: &IncompleteBlockHeader,
    parent: BlockHeader,
    m: u32,
    n: u32,
    k: u32,
    h: u32,
    w: u32,
) -> Result<(JobParams, U256)> {
    ensure!(
        header.prev_block == parent.block_hash(),
        "parent header does not connect"
    );
    let network_target = nbits_to_difficulty(header.nbits);
    ensure!(
        !network_target.is_zero(),
        "invalid nBits in the proposed header"
    );
    let params = JobParams {
        ancestor_header: parent,
        common: CommonParams {
            k,
            r: 32,
            quant: Quant::Fp8E4M3Prequant,
            device: Device::B200,
        },
        operands: Sides {
            a: OperandParams {
                num_rows: m,
                hash_id: HASH,
                tile_size: h,
            },
            b: OperandParams {
                num_rows: n,
                hash_id: HASH,
                tile_size: w,
            },
        },
        moe: None,
    };
    // Check the upstream dimension and witness limits before allocating the planes.
    cppminer::dense_statement(
        params.clone(),
        Sides {
            a: [0; 32],
            b: [0; 32],
        },
    )?;
    Ok((params, network_target))
}

impl Attempt {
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
    ) -> Result<Self> {
        let (params, network_target) = job_params(&header, parent, m, n, k, h, w)?;
        let keys = cppminer::commitment_keys(&header, &parent);
        let b = CachedB::for_job(&params, &header, keys.b)?;
        let a = Operand::generate(m, k, keys.a, nonce)?;
        let public = cppminer::dense_statement(
            params.clone(),
            Sides {
                a: a.planes.digest(&keys.a),
                b: b.digest,
            },
        )?;
        let (bytes, jackpot_key) =
            cppminer::prepare_a(&public, &header, &a.codes, &a.scales, &b.a_basis)?;
        let adjustment = h
            .checked_mul(w)
            .and_then(|s| s.checked_mul(k))
            .unwrap_or(u32::MAX);
        let bound = target
            .unwrap_or(network_target)
            .saturating_mul(U256::from(adjustment));
        Ok(Self {
            a: PreparedOperand {
                bytes,
                planes: a.planes,
            },
            b,
            jackpot_key,
            bound,
            header,
            params,
            override_target: target.is_some(),
            proof_bytes: Vec::new(),
        })
    }

    pub fn scan_operands(&self) -> Sides<&[u8]> {
        Sides {
            a: &self.a.bytes,
            b: &self.b.operand.bytes,
        }
    }

    pub fn prove(&mut self, row: u32, col: u32, gpu_digest: &Hash256) -> Result<bool> {
        self.proof_bytes.clear();
        let a = &self.params.operands.a;
        let b = &self.params.operands.b;
        let fits = |base: u32, op: &OperandParams| {
            base.is_multiple_of(op.tile_size)
                && base
                    .checked_add(op.tile_size)
                    .is_some_and(|end| end <= op.num_rows)
        };
        ensure!(
            fits(row, a) && fits(col, b),
            "unaligned or out-of-range tile ({row},{col})"
        );
        let k = self.params.common.k as usize;
        let s = 2 * (k / BLOCK_SIZE);
        let proof = PlainProofV4 {
            job: self.params.clone(),
            ancestor_chain: vec![],
            moe_witness: None,
            values: Sides {
                a: Planes::opening(&self.a.planes.values, row, a.tile_size, k),
                b: Planes::opening(&self.b.operand.planes.values, col, b.tile_size, k),
            },
            scales: Sides {
                a: Planes::opening(&self.a.planes.scales, row, a.tile_size, s),
                b: Planes::opening(&self.b.operand.planes.scales, col, b.tile_size, s),
            },
        };
        verify_ticket(
            &self.header,
            proof,
            row,
            col,
            gpu_digest,
            self.bound,
            self.override_target,
            &mut self.proof_bytes,
        )
    }
}

pub(super) fn verify_ticket(
    header: &IncompleteBlockHeader,
    proof: PlainProofV4,
    row: u32,
    col: u32,
    gpu_digest: &Hash256,
    bound: U256,
    override_target: bool,
    output: &mut Vec<u8>,
) -> Result<bool> {
    let (actual, admissible) = cppminer::inspect_ticket(header, &proof)?;
    ensure!(
        &actual == gpu_digest,
        "GPU digest differs from the upstream CPU replay at ({row},{col})"
    );
    if !admissible || U256::from_little_endian(&actual) > bound {
        return Ok(false);
    }
    let bytes = proof.to_bytes()?;
    let decoded = PlainProofV4::from_bytes(&bytes)?;
    // The upstream override is compact nBits. A gateway may supply an arbitrary 256-bit
    // target, so use its exact bound above and run the verifier with a saturating bound.
    // Its commitment and noise are always keyed on the original header.
    verify_plain_proof(header, &decoded, override_target.then_some(0x207fffff))?;
    *output = bytes;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scan_digest(a: &Attempt, row: usize, col: usize) -> Hash256 {
        let k = a.params.common.k as usize;
        let (h, w) = (
            a.params.operands.a.tile_size as usize,
            a.params.operands.b.tile_size as usize,
        );
        let operands = a.scan_operands();
        let msg = cppminer::b200_tile_message(
            &operands.a[row * k..(row + h) * k],
            &operands.b[col * k..(col + w) * k],
            h,
            w,
            k,
        )
        .unwrap();
        *blake3::keyed_hash(&a.jackpot_key, &msg).as_bytes()
    }

    #[test]
    fn real_wire_headers_multitile_and_exact_gateway_target() {
        let (mut header, parent) = mock_headers();
        header.nbits = 0x03000001; // Target 1. The easier gateway bound uses all 256 bits.
        let header = IncompleteBlockHeader::from_bytes(&header.to_bytes()).unwrap();
        let parent = BlockHeader::from_bytes(&parent.to_bytes()).unwrap();
        let raw = (U256::MAX >> 18) - U256::from(177);
        let mut a = Attempt::prepare(header, parent, Some(raw), 1, 32, 32, 1024, 16, 16).unwrap();
        assert_eq!(a.bound, raw * (16 * 16 * 1024));
        assert!(a.prove(1, 0, &[0; 32]).is_err());
        assert!(a.prove(32, 0, &[0; 32]).is_err());
        let mut winning_offset = false;
        for (row, col) in [(16, 16), (0, 16), (16, 0), (0, 0)] {
            let digest = scan_digest(&a, row as usize, col as usize);
            let mut wrong = digest;
            wrong[0] ^= 1;
            assert!(a
                .prove(row, col, &wrong)
                .unwrap_err()
                .to_string()
                .contains("GPU digest"));
            let saved_bound = a.bound;
            a.bound = U256::from_little_endian(&digest) - 1;
            assert!(
                !a.prove(row, col, &digest).unwrap(),
                "digest above bound must fail"
            );
            a.bound = U256::from_little_endian(&digest);
            if a.prove(row, col, &digest).unwrap() {
                let decoded = PlainProofV4::from_bytes(&a.proof_bytes).unwrap();
                assert_eq!(decoded.values.a.row_indices[0], row as usize);
                assert_eq!(decoded.scales.b.row_indices[0], col as usize);
                verify_plain_proof(&header, &decoded, Some(0x207fffff)).unwrap();
                assert!(verify_plain_proof(&header, &decoded, None).is_err());
                winning_offset |= row != 0 || col != 0;
            }
            a.bound = saved_bound;
            if winning_offset {
                break;
            }
        }
        assert!(
            winning_offset,
            "at least one non-origin mock tile must pass all policy checks"
        );
    }

    #[test]
    fn mock_verifies_a_four_by_128_tile_against_header_bits() {
        let (header, parent) = mock_headers();
        for nonce in 0..8 {
            let mut a =
                Attempt::prepare(header, parent, None, nonce, 16, 256, 1024, 4, 128).unwrap();
            for row in (0..16).step_by(4) {
                for col in [0, 128] {
                    let digest = scan_digest(&a, row, col);
                    if U256::from_little_endian(&digest) <= a.bound
                        && a.prove(row as u32, col as u32, &digest).unwrap()
                    {
                        let proof = PlainProofV4::from_bytes(&a.proof_bytes).unwrap();
                        verify_plain_proof(&header, &proof, None).unwrap();
                        println!(
                            "mock nonce {nonce}, tile ({row},{col}), digest {}, {} bytes",
                            blake3::Hash::from(digest),
                            a.proof_bytes.len()
                        );
                        return;
                    }
                }
            }
        }
        panic!("deterministic mock found no admissible winner");
    }

    #[test]
    fn cached_b_keeps_proofs_identical_and_uses_only_b_transcript_inputs() {
        let (mut header, mut parent) = mock_headers();
        let prepare = |header, parent, nonce, m, n, w, target| {
            Attempt::prepare(header, parent, Some(target), nonce, m, n, 1024, 4, w).unwrap()
        };
        let initial = prepare(header, parent, 0, 16, 256, 128, U256::MAX);
        let prior_ticket = blake3::Hash::from_hex(
            "3ab1902f24b584a9bd8294e0c70453549a7c3bcd01b1b65b23f0e127858cb966",
        )
        .unwrap();
        assert_eq!(&scan_digest(&initial, 0, 0), prior_ticket.as_bytes());
        let other_thread =
            std::thread::spawn(move || prepare(header, parent, 0, 16, 256, 128, U256::MAX))
                .join()
                .unwrap();
        assert!(!Arc::ptr_eq(&initial.b, &other_thread.b));
        assert_eq!(initial.b.operand.bytes, other_thread.b.operand.bytes);
        let target = prepare(header, parent, 0, 16, 256, 128, U256::one());
        assert!(Arc::ptr_eq(&initial.b, &target.b));
        assert_eq!(initial.a.bytes, target.a.bytes);
        assert_eq!(initial.jackpot_key, target.jackpot_key);
        assert_ne!(initial.bound, target.bound);
        let nonce = prepare(header, parent, 1, 16, 256, 128, U256::MAX);
        assert!(Arc::ptr_eq(&initial.b, &nonce.b));
        assert_ne!(initial.jackpot_key, nonce.jackpot_key);
        header.timestamp += 1;
        let changed_header = prepare(header, parent, 0, 16, 256, 128, U256::MAX);
        assert!(Arc::ptr_eq(&initial.b, &changed_header.b));
        assert_ne!(initial.jackpot_key, changed_header.jackpot_key);
        let more_rows = prepare(header, parent, 0, 32, 256, 128, U256::MAX);
        assert!(Arc::ptr_eq(&initial.b, &more_rows.b));

        // Cold preparation must reconstruct the exact same four Merkle openings and
        // GPU inputs, including after changes that evict the previous entry.
        for (change_parent, n, w) in [
            (false, 256, 128),
            (true, 256, 128),
            (false, 128, 128),
            (false, 128, 64),
        ] {
            let previous = B_CACHE.with_borrow(|slot| slot.as_ref().unwrap().clone());
            if change_parent {
                parent.proof_commitment[0] ^= 1;
                header.prev_block = parent.block_hash();
            }
            let first = prepare(header, parent, 0, 16, n, w, U256::MAX);
            let must_rebuild = change_parent
                || previous.key.operand.num_rows != n
                || previous.key.operand.tile_size != w;
            assert_eq!(!Arc::ptr_eq(&previous, &first.b), must_rebuild);
            let mut hot = prepare(header, parent, 0, 16, n, w, U256::MAX);
            assert!(Arc::ptr_eq(&first.b, &hot.b));
            B_CACHE.set(None);
            let mut cold = prepare(header, parent, 0, 16, n, w, U256::MAX);
            assert!(!Arc::ptr_eq(&hot.b, &cold.b));
            assert_eq!(hot.a.bytes, cold.a.bytes);
            assert_eq!(hot.b.operand.bytes, cold.b.operand.bytes);
            assert_eq!(hot.jackpot_key, cold.jackpot_key);
            let mut verified = false;
            for row in (0..16).step_by(4) {
                for col in (0..n).step_by(w as usize) {
                    let digest = scan_digest(&cold, row as usize, col as usize);
                    let accepted = cold.prove(row, col, &digest).unwrap();
                    assert_eq!(accepted, hot.prove(row, col, &digest).unwrap());
                    if accepted {
                        assert_eq!(cold.proof_bytes, hot.proof_bytes);
                        verified = true;
                        break;
                    }
                }
                if verified {
                    break;
                }
            }
            assert!(
                verified,
                "expected an admissible dense tile for this fixture"
            );
        }
    }

    #[test]
    fn reject_disconnected_parent_and_unsupported_dimensions() {
        let (mut header, parent) = mock_headers();
        assert!(Attempt::prepare(header, parent, None, 0, 16, 16, 31, 16, 16).is_err());
        header.prev_block[7] ^= 1;
        assert!(Attempt::prepare(header, parent, None, 0, 16, 16, 1024, 16, 16).is_err());
    }
}
