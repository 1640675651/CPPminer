//! Pearl gateway's newline-delimited JSON-RPC miner interface.
use std::{
    ffi::{c_char, CStr},
    io::{BufRead, BufReader, Read, Write},
    net::{TcpStream, ToSocketAddrs},
    ptr, slice,
    time::Duration,
};

use anyhow::{anyhow, bail, ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use primitive_types::U256;
use serde_json::{json, Value};

const IO_TIMEOUT: Duration = Duration::from_secs(5);
const RESPONSE_LIMIT: u64 = 256 * 1024;
const REQUEST_LIMIT: usize = 4 * 1024 * 1024; // Upstream miner RPC reader limit.

#[repr(C)]
pub struct CpFp8JobData {
    header: [u8; 76],
    parent: [u8; 108],
    target_le: [u8; 32],
}

pub struct CpFp8GatewayJob {
    host: String,
    port: u16,
    job: Value,
}

// The gateway emits its unsigned 256-bit target as a JSON integer.
// serde_json's arbitrary_precision feature preserves its exact decimal digits.
fn target_le(target: &Value) -> Result<[u8; 32]> {
    let text = target
        .as_number()
        .context("missing integer target")?
        .to_string();
    let value =
        U256::from_dec_str(&text).map_err(|_| anyhow!("invalid unsigned 256-bit target"))?;
    ensure!(!value.is_zero(), "zero mining target");
    let mut out = [0u8; 32];
    value.to_little_endian(&mut out);
    Ok(out)
}

fn decode_header<const N: usize>(value: &Value, name: &str) -> Result<[u8; N]> {
    let bytes = STANDARD
        .decode(value.as_str().with_context(|| format!("missing {name}"))?)
        .with_context(|| format!("invalid {name} base64"))?;
    bytes
        .try_into()
        .map_err(|_| anyhow!("{name} must contain {N} bytes"))
}

fn parse_job(value: &Value) -> Result<CpFp8JobData> {
    ensure!(
        value["cert_version"].as_u64() == Some(4),
        "gateway job requires a different certificate version"
    );
    let ancestors = value["ancestor_headers"]
        .as_array()
        .context("missing ancestor_headers")?;
    Ok(CpFp8JobData {
        header: decode_header(&value["incomplete_header_bytes"], "incomplete header")?,
        parent: decode_header(
            ancestors.first().context("missing immediate parent")?,
            "parent header",
        )?,
        target_le: target_le(&value["target"])?,
    })
}

enum Reply {
    Success(Value),
    Rejected(Value),
}

fn rpc(host: &str, port: u16, method: &str, params: Value) -> Result<Reply> {
    let mut request =
        serde_json::to_vec(&json!({"jsonrpc":"2.0", "id":1, "method":method, "params":params}))?;
    request.push(b'\n');
    ensure!(
        request.len() <= REQUEST_LIMIT,
        "request exceeds gateway limit"
    );
    let mut stream = (host, port)
        .to_socket_addrs()?
        .find_map(|addr| TcpStream::connect_timeout(&addr, IO_TIMEOUT).ok())
        .with_context(|| format!("cannot connect to gateway {host}:{port}"))?;
    stream.set_write_timeout(Some(IO_TIMEOUT))?;
    stream.set_read_timeout(Some(IO_TIMEOUT))?;
    stream.write_all(&request)?;
    let mut line = Vec::new();
    BufReader::new(stream)
        .take(RESPONSE_LIMIT)
        .read_until(b'\n', &mut line)?;
    ensure!(
        line.last() == Some(&b'\n'),
        "incomplete or oversized gateway response"
    );
    let body: Value = serde_json::from_slice(&line)?;
    ensure!(
        body["jsonrpc"] == "2.0" && body["id"] == 1,
        "invalid gateway response envelope"
    );
    if !body["error"].is_null() {
        return Ok(Reply::Rejected(body["error"].clone()));
    }
    Ok(Reply::Success(
        body.get("result")
            .context("missing gateway result")?
            .clone(),
    ))
}

#[no_mangle]
pub unsafe extern "C" fn cp_fp8_gateway_fetch(
    host: *const c_char,
    port: u16,
    data: *mut CpFp8JobData,
    error: *mut c_char,
    cap: usize,
) -> *mut CpFp8GatewayJob {
    crate::ffi(error, cap, ptr::null_mut(), || {
        ensure!(
            !host.is_null() && !data.is_null(),
            "missing gateway host or output"
        );
        let host = CStr::from_ptr(host).to_str()?;
        let job = match rpc(host, port, "getMiningInfo", json!({}))? {
            Reply::Success(job) => job,
            Reply::Rejected(err) => bail!("getMiningInfo: {err}"),
        };
        ptr::write(data, parse_job(&job)?);
        Ok(Box::into_raw(Box::new(CpFp8GatewayJob {
            host: host.to_owned(),
            port,
            job,
        })))
    })
}

#[no_mangle]
pub unsafe extern "C" fn cp_fp8_gateway_submit(
    job: *const CpFp8GatewayJob,
    proof: *const u8,
    len: usize,
    error: *mut c_char,
    cap: usize,
) -> i32 {
    crate::ffi(error, cap, -1, || {
        let job = job.as_ref().context("missing gateway job")?;
        ensure!(
            !proof.is_null() && len > 0 && len <= REQUEST_LIMIT,
            "invalid proof length"
        );
        let encoded = STANDARD.encode(slice::from_raw_parts(proof, len));
        match rpc(
            &job.host,
            job.port,
            "submitPlainProof",
            json!({"plain_proof":encoded,"mining_job":job.job}),
        )? {
            Reply::Success(value) if value == "submitted" => Ok(1),
            Reply::Success(_) => bail!("unexpected submission acknowledgement"),
            Reply::Rejected(err) => {
                crate::report_error(anyhow!("submitPlainProof: {err}"), error, cap);
                Ok(0)
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cp_fp8_gateway_free(job: *mut CpFp8GatewayJob) {
    if !job.is_null() {
        drop(Box::from_raw(job));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gateway_target_retains_all_256_bits() {
        let max = "115792089237316195423570985008687907853269984665640564039457584007913129639935";
        let number = serde_json::from_str(max).unwrap();
        assert_eq!(target_le(&number).unwrap(), [255; 32]);
        assert_eq!(number.to_string(), max);
        let overflow = serde_json::from_str(
            "115792089237316195423570985008687907853269984665640564039457584007913129639936",
        )
        .unwrap();
        assert!(target_le(&overflow).is_err());
        for wrong in [json!(-1), json!(1.5), json!("123"), json!(0)] {
            assert!(target_le(&wrong).is_err());
        }
        let mut expected = [0; 32];
        expected[0] = 1;
        expected[8] = 1;
        assert_eq!(
            target_le(&serde_json::from_str("18446744073709551617").unwrap()).unwrap(),
            expected
        );
    }
}
