mod attempt;
mod constant;
mod constant_tree;
mod gateway;

use anyhow::{anyhow, ensure, Result};
use attempt::{mock_headers, Attempt};
use constant::ConstantAttempt;
use constant_tree::{BuildCommitment, TreeBuilder};
use primitive_types::U256;
use std::{
    ffi::c_char,
    panic::{catch_unwind, AssertUnwindSafe},
    ptr, slice,
};
use zk_pow::v4::api::primitives::{BlockHeader, IncompleteBlockHeader};

#[repr(C)]
pub struct CpFp8ScanInput {
    a: *const u8,
    b: *const u8,
    jackpot_key: [u8; 32],
    bound_le: [u8; 32],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CpFp8PrepInput {
    a_line_key: [u8; 32],
    b_line_key: [u8; 32],
    jackpot_key: [u8; 32],
    bound_le: [u8; 32],
    beta: f32,
    scaled_rms: f32,
    strip_threshold: u8,
    strip_exp: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CpFp8HalfPrepInput {
    base: CpFp8PrepInput,
    signal_scale: f32,
}

unsafe fn report_error(reason: anyhow::Error, err: *mut c_char, cap: usize) {
    if !err.is_null() && cap > 0 {
        let message = format!("{reason:#}");
        let count = message.len().min(cap - 1);
        ptr::copy_nonoverlapping(message.as_ptr(), err.cast(), count);
        *err.add(count) = 0;
    }
}

unsafe fn ffi<T: Copy>(
    err: *mut c_char,
    cap: usize,
    failure: T,
    body: impl FnOnce() -> Result<T>,
) -> T {
    if !err.is_null() && cap > 0 {
        unsafe { *err = 0 };
    }
    match catch_unwind(AssertUnwindSafe(body))
        .unwrap_or_else(|_| Err(anyhow!("panic in FP8 bridge")))
    {
        Ok(value) => value,
        Err(reason) => {
            report_error(reason, err, cap);
            failure
        }
    }
}

unsafe fn parse_job(
    header76: *const u8,
    parent108: *const u8,
    target_le32: *const u8,
) -> Result<(IncompleteBlockHeader, BlockHeader, Option<U256>)> {
    ensure!(
        header76.is_null() == parent108.is_null(),
        "both wire headers are required"
    );
    let (header, parent) = if header76.is_null() {
        mock_headers()
    } else {
        (
            IncompleteBlockHeader::from_bytes(slice::from_raw_parts(header76, 76))?,
            BlockHeader::from_bytes(slice::from_raw_parts(parent108, 108))?,
        )
    };
    let target = (!target_le32.is_null())
        .then(|| U256::from_little_endian(slice::from_raw_parts(target_le32, 32)));
    Ok((header, parent, target))
}

#[no_mangle]
pub unsafe extern "C" fn cp_fp8_prepare(
    header76: *const u8,
    parent108: *const u8,
    target_le32: *const u8,
    nonce: u64,
    m: u32,
    n: u32,
    k: u32,
    h: u32,
    w: u32,
    out: *mut CpFp8ScanInput,
    err: *mut c_char,
    cap: usize,
) -> *mut Attempt {
    unsafe {
        ffi(err, cap, ptr::null_mut(), || {
            ensure!(!out.is_null(), "missing scan input output");
            out.write(CpFp8ScanInput {
                a: ptr::null(),
                b: ptr::null(),
                jackpot_key: [0; 32],
                bound_le: [0; 32],
            });
            let (header, parent, target) = parse_job(header76, parent108, target_le32)?;
            let attempt = Box::new(Attempt::prepare(
                header, parent, target, nonce, m, n, k, h, w,
            )?);
            let mut bound_le = [0; 32];
            attempt.bound.to_little_endian(&mut bound_le);
            let operands = attempt.scan_operands();
            out.write(CpFp8ScanInput {
                a: operands.a.as_ptr(),
                b: operands.b.as_ptr(),
                jackpot_key: attempt.jackpot_key,
                bound_le,
            });
            Ok(Box::into_raw(attempt))
        })
    }
}

unsafe fn prove_output<T>(
    attempt: *mut T,
    row: u32,
    col: u32,
    gpu_digest: *const u8,
    proof: *mut *const u8,
    len: *mut usize,
    err: *mut c_char,
    cap: usize,
    prove: impl for<'a> FnOnce(&'a mut T, u32, u32, &[u8; 32]) -> Result<Option<&'a [u8]>>,
) -> i32 {
    unsafe {
        ffi(err, cap, -1, || {
            ensure!(!proof.is_null() && !len.is_null(), "missing proof output");
            *proof = ptr::null();
            *len = 0;
            let attempt = attempt.as_mut().ok_or_else(|| anyhow!("missing attempt"))?;
            let digest = gpu_digest
                .cast::<[u8; 32]>()
                .as_ref()
                .ok_or_else(|| anyhow!("missing GPU digest"))?;
            if let Some(bytes) = prove(attempt, row, col, digest)? {
                *proof = bytes.as_ptr();
                *len = bytes.len();
                Ok(1)
            } else {
                Ok(0)
            }
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn cp_fp8_prove(
    attempt: *mut Attempt,
    row: u32,
    col: u32,
    gpu_digest: *const u8,
    proof: *mut *const u8,
    len: *mut usize,
    err: *mut c_char,
    cap: usize,
) -> i32 {
    unsafe {
        prove_output(
            attempt,
            row,
            col,
            gpu_digest,
            proof,
            len,
            err,
            cap,
            |a, r, c, d| {
                Ok(if a.prove(r, c, d)? {
                    Some(a.proof_bytes.as_slice())
                } else {
                    None
                })
            },
        )
    }
}
#[no_mangle]
pub unsafe extern "C" fn cp_fp8_prove_constant(
    attempt: *mut ConstantAttempt,
    row: u32,
    col: u32,
    gpu_digest: *const u8,
    proof: *mut *const u8,
    len: *mut usize,
    err: *mut c_char,
    cap: usize,
) -> i32 {
    unsafe {
        prove_output(
            attempt,
            row,
            col,
            gpu_digest,
            proof,
            len,
            err,
            cap,
            |a, r, c, d| {
                Ok(if a.prove(r, c, d)? {
                    Some(a.proof_bytes.as_slice())
                } else {
                    None
                })
            },
        )
    }
}
#[no_mangle]
pub unsafe extern "C" fn cp_fp8_free(attempt: *mut Attempt) {
    if !attempt.is_null() {
        unsafe { drop(Box::from_raw(attempt)) };
    }
}

#[no_mangle]
pub unsafe extern "C" fn cp_fp8_prepare_constant(
    header76: *const u8,
    parent108: *const u8,
    target_le32: *const u8,
    nonce: u64,
    m: u32,
    n: u32,
    k: u32,
    h: u32,
    w: u32,
    out: *mut CpFp8PrepInput,
    err: *mut c_char,
    cap: usize,
) -> *mut ConstantAttempt {
    unsafe {
        prepare_constant(
            header76,
            parent108,
            target_le32,
            nonce,
            m,
            n,
            k,
            h,
            w,
            false,
            None,
            out,
            |x| x.base,
            err,
            cap,
        )
    }
}

#[no_mangle]
pub unsafe extern "C" fn cp_fp8_prepare_poshalf(
    header76: *const u8,
    parent108: *const u8,
    target_le32: *const u8,
    nonce: u64,
    m: u32,
    n: u32,
    k: u32,
    h: u32,
    w: u32,
    out: *mut CpFp8HalfPrepInput,
    err: *mut c_char,
    cap: usize,
) -> *mut ConstantAttempt {
    unsafe {
        prepare_constant(
            header76,
            parent108,
            target_le32,
            nonce,
            m,
            n,
            k,
            h,
            w,
            true,
            None,
            out,
            |x| x,
            err,
            cap,
        )
    }
}

#[no_mangle]
pub unsafe extern "C" fn cp_fp8_prepare_resident(
    header76: *const u8,
    parent108: *const u8,
    target_le32: *const u8,
    nonce: u64,
    m: u32,
    n: u32,
    k: u32,
    h: u32,
    w: u32,
    poshalf: std::ffi::c_int,
    build_commitment: Option<BuildCommitment>,
    device: std::ffi::c_int,
    out: *mut CpFp8HalfPrepInput,
    err: *mut c_char,
    cap: usize,
) -> *mut ConstantAttempt {
    let builder = build_commitment.map(|build| TreeBuilder { build, device });
    unsafe {
        prepare_constant(
            header76,
            parent108,
            target_le32,
            nonce,
            m,
            n,
            k,
            h,
            w,
            poshalf != 0,
            builder.as_ref(),
            out,
            |x| x,
            err,
            cap,
        )
    }
}

unsafe fn prepare_constant<T: Default>(
    header76: *const u8,
    parent108: *const u8,
    target_le32: *const u8,
    nonce: u64,
    m: u32,
    n: u32,
    k: u32,
    h: u32,
    w: u32,
    poshalf: bool,
    builder: Option<&TreeBuilder>,
    out: *mut T,
    select: impl FnOnce(CpFp8HalfPrepInput) -> T,
    err: *mut c_char,
    cap: usize,
) -> *mut ConstantAttempt {
    unsafe {
        ffi(err, cap, ptr::null_mut(), || {
            ensure!(!out.is_null(), "missing preparation output");
            out.write(T::default());
            let (header, parent, target) = parse_job(header76, parent108, target_le32)?;
            let (attempt, meta) = ConstantAttempt::prepare(
                header, parent, target, nonce, m, n, k, h, w, poshalf, builder,
            )?;
            out.write(select(meta));
            Ok(Box::into_raw(Box::new(attempt)))
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn cp_fp8_free_constant(attempt: *mut ConstantAttempt) {
    if !attempt.is_null() {
        unsafe { drop(Box::from_raw(attempt)) }
    }
}
#[no_mangle]
pub unsafe extern "C" fn cp_fp8_constant_reference(
    attempt: *const ConstantAttempt,
    side: i32,
    first: u32,
    rows: u32,
    e: *mut u8,
    f: *mut u8,
    packed: *mut u8,
    err: *mut c_char,
    cap: usize,
) -> i32 {
    unsafe {
        ffi(err, cap, -1, || {
            let attempt = attempt.as_ref().ok_or_else(|| anyhow!("missing attempt"))?;
            ensure!(
                !e.is_null() && !f.is_null() && !packed.is_null(),
                "missing row reference output"
            );
            let (er, fr, pr) = attempt.reference(side, first, rows)?;
            for (out, data) in [(e, er), (f, fr), (packed, pr)] {
                ptr::copy_nonoverlapping(data.as_ptr(), out, data.len());
            }
            Ok(0)
        })
    }
}
