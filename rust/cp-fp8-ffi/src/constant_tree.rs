//! BLAKE3 plane committed to generated constant bytes. The per-attempt patch changes
//! only the final values leaf and its path. Existing attempts keep their own patch.
use anyhow::{bail, Result};
use pearl_blake3::{Blake3Hasher, MerkleProof};
use std::ffi::{c_char, c_int, CStr};
use zk_pow::v2::ffi::plain_proof::MatrixMerkleProof;
use zk_pow::v4::api::primitives::Hash256;

pub const LEAF: usize = 1024;
pub const TAIL: usize = 32;

#[derive(Clone, Copy)]
pub enum Pattern {
    Zero,
    UnitScales,
    PositiveHalf { k: usize, second: bool },
}

impl Pattern {
    fn leaf(self, offset: usize, bytes: usize) -> [u8; LEAF] {
        let mut data = [0; LEAF];
        let valid = (bytes - offset).min(LEAF);
        match self {
            Self::Zero => {}
            Self::UnitScales => {
                for pair in data[..valid].chunks_exact_mut(2) {
                    pair.copy_from_slice(&0x3f80u16.to_le_bytes());
                }
            }
            Self::PositiveHalf { k, second } => {
                let mut start = 0;
                while start < valid {
                    let col = (offset + start) % k;
                    let end = (start + k / 2 - col % (k / 2)).min(valid);
                    if (col >= k / 2) == second {
                        data[start..end].fill(1);
                    }
                    start = end;
                }
            }
        }
        data
    }
}

// C ABI shared with CpFp8BuildCommitment in cp_fp8_prep.h.
pub type BuildCommitment = unsafe extern "C" fn(
    device: c_int,
    key: *const u8,
    bytes: usize,
    k: u32,
    pattern: u32,
    nodes: *mut u8,
    node_count: usize,
    error: *mut c_char,
    error_size: usize,
) -> c_int;

pub struct TreeBuilder {
    pub build: BuildCommitment,
    pub device: c_int,
}

impl TreeBuilder {
    pub fn build(&self, key: Hash256, bytes: usize, pattern: Pattern) -> Result<Tree> {
        // Same level order and odd-node promotion as Tree::build.
        let widths: Vec<usize> = std::iter::successors(Some(bytes.div_ceil(LEAF)), |&n| {
            (n > 1).then_some(n.div_ceil(2))
        })
        .collect();
        let mut hashes = vec![[0; 32]; widths.iter().sum()];
        let (kind, k) = match pattern {
            Pattern::Zero => (0, 0),
            Pattern::UnitScales => (1, 0),
            Pattern::PositiveHalf { k, second } => (if second { 3 } else { 2 }, k as u32),
        };
        let mut error = [0 as c_char; 256];
        let status = unsafe {
            (self.build)(
                self.device,
                key.as_ptr(),
                bytes,
                k,
                kind,
                hashes.as_mut_ptr().cast(),
                hashes.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status == 1 {
            // CP_FP8_COMMIT_USE_CPU (device scratch allocation failed).
            drop(hashes);
            return Ok(Tree::build(key, bytes, pattern));
        }
        if status != 0 {
            error[255] = 0;
            let message = unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy();
            bail!("accelerated FP8 commitment failed: {message}");
        }

        let mut pending = hashes.as_slice();
        let layers = widths
            .into_iter()
            .map(|width| {
                let (layer, rest) = pending.split_at(width);
                pending = rest;
                layer.to_vec()
            })
            .collect();
        Ok(Tree {
            key,
            bytes,
            pattern,
            layers,
        })
    }
}

pub struct Tree {
    key: Hash256,
    bytes: usize,
    pattern: Pattern,
    layers: Vec<Vec<Hash256>>,
}

pub struct Patch {
    tail: [u8; TAIL],
    path: Vec<Hash256>,
}

impl Tree {
    pub fn build(key: Hash256, bytes: usize, pattern: Pattern) -> Self {
        let hasher = Blake3Hasher::with_key(key);
        let len = bytes.div_ceil(LEAF);
        let mut leaves = Vec::with_capacity(len);
        for i in 0..len {
            let template = pattern.leaf(i * LEAF, bytes);
            leaves.push(if len == 1 {
                hasher.hash(&template)
            } else {
                hasher.chunk_cv(&template, i as u64)
            });
        }
        let mut layers = vec![leaves];
        while layers.last().unwrap().len() > 1 {
            let prev = layers.last().unwrap();
            let root = prev.len() == 2;
            let next = prev
                .chunks(2)
                .map(|p| {
                    if p.len() == 1 {
                        p[0]
                    } else if root {
                        hasher.root_cv(&p[0], &p[1])
                    } else {
                        hasher.parent_cv(&p[0], &p[1])
                    }
                })
                .collect();
            layers.push(next);
        }
        Self {
            key,
            bytes,
            pattern,
            layers,
        }
    }

    fn leaf(&self, i: usize, tail: Option<&[u8; TAIL]>) -> [u8; LEAF] {
        let mut data = self.pattern.leaf(i * LEAF, self.bytes);
        let valid = (self.bytes - i * LEAF).min(LEAF);
        if let Some(tail) = tail {
            if i + 1 == self.layers[0].len() {
                data[valid - TAIL..valid].copy_from_slice(tail);
            }
        }
        data
    }

    pub fn patch(&self, tail: [u8; TAIL]) -> Patch {
        // K is a multiple of 32, so the nonce's final 32 bytes occupy one leaf.
        let hasher = Blake3Hasher::with_key(self.key);
        let idx = self.layers[0].len() - 1;
        let data = self.leaf(idx, Some(&tail));
        let mut cv = if idx == 0 {
            hasher.hash(&data)
        } else {
            hasher.chunk_cv(&data, idx as u64)
        };
        let mut path = vec![cv];
        for nodes in self.layers.iter().take(self.layers.len() - 1) {
            if nodes.len().is_multiple_of(2) {
                let left = &nodes[nodes.len() - 2];
                cv = if nodes.len() == 2 {
                    hasher.root_cv(left, &cv)
                } else {
                    hasher.parent_cv(left, &cv)
                };
            }
            path.push(cv);
        }
        Patch { tail, path }
    }

    fn node(&self, level: usize, i: usize, patch: Option<&Patch>) -> Hash256 {
        if i + 1 == self.layers[level].len() {
            if let Some(patch) = patch {
                return patch.path[level];
            }
        }
        self.layers[level][i]
    }

    pub fn root(&self, patch: Option<&Patch>) -> Hash256 {
        self.node(self.layers.len() - 1, 0, patch)
    }

    pub fn opening(
        &self,
        base: u32,
        count: u32,
        stride: usize,
        patch: Option<&Patch>,
    ) -> MatrixMerkleProof {
        let mut first = base as usize * stride / LEAF;
        let mut end = ((base + count) as usize * stride).div_ceil(LEAF);
        let leaf_indices: Vec<_> = (first..end).collect();
        let leaf_data = leaf_indices
            .iter()
            .map(|&i| self.leaf(i, patch.map(|p| &p.tail)).to_vec())
            .collect();
        let mut siblings = Vec::new();
        // A contiguous interval needs at most one sibling on each edge per level.
        for (level, nodes) in self.layers.iter().enumerate().take(self.layers.len() - 1) {
            if first % 2 == 1 {
                siblings.push(self.node(level, first - 1, patch));
            }
            if end % 2 == 1 && end < nodes.len() {
                siblings.push(self.node(level, end, patch));
            }
            first /= 2;
            end = end.div_ceil(2);
        }
        MatrixMerkleProof {
            row_indices: (base..base + count).map(|x| x as usize).collect(),
            proof: MerkleProof {
                leaf_data,
                leaf_indices,
                total_leaves: self.layers[0].len(),
                root: self.root(patch),
                siblings,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pearl_blake3::MerkleTree;

    #[test]
    fn synthesized_trees_match_upstream_openings_and_dirty_tail() {
        let key = [19; 32];
        // Single leaf, partial last leaf, odd, even and power-of-two trees.
        for len in [32, 1024, 1056, 2048, 3072, 4096, 4256, 8192, 17408] {
            for pattern in [
                Pattern::Zero,
                Pattern::UnitScales,
                Pattern::PositiveHalf {
                    k: 1056,
                    second: false,
                },
                Pattern::PositiveHalf {
                    k: 1056,
                    second: true,
                },
            ] {
                let tree = Tree::build(key, len, pattern);
                for tail in [None, Some([17; TAIL]), Some([103; TAIL])] {
                    if matches!(pattern, Pattern::UnitScales) && tail.is_some() {
                        continue;
                    }
                    let patch = tail.map(|t| tree.patch(t));
                    let mut data = vec![0u8; len.div_ceil(LEAF) * LEAF];
                    if matches!(pattern, Pattern::UnitScales) {
                        for p in data[..len].chunks_exact_mut(2) {
                            p.copy_from_slice(&0x3f80u16.to_le_bytes());
                        }
                    }
                    if let Pattern::PositiveHalf { k, second } = pattern {
                        for (index, code) in data[..len].iter_mut().enumerate() {
                            *code = u8::from((index % k >= k / 2) == second);
                        }
                    }
                    if let Some(tail) = tail {
                        data[len - TAIL..len].copy_from_slice(&tail);
                    }
                    let oracle = MerkleTree::new(&data, key);
                    assert_eq!(tree.root(patch.as_ref()), oracle.root());
                    for first in 0..data.len() / LEAF {
                        for end in first + 1..=data.len() / LEAF {
                            let actual = tree
                                .opening(first as u32, (end - first) as u32, LEAF, patch.as_ref())
                                .proof;
                            let want =
                                oracle.get_multileaf_proof(&(first..end).collect::<Vec<_>>());
                            assert_eq!(actual.leaf_data, want.leaf_data);
                            assert_eq!(actual.siblings, want.siblings);
                            assert_eq!(actual.leaf_indices, want.leaf_indices);
                        }
                    }
                }
            }
        }
    }
}
