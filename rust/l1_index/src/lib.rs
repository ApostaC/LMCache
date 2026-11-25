// SPDX-License-Identifier: Apache-2.0

//! PyO3 binding of the L1 index prototype (`lmcache_l1_index_rs.L1Index`).
//!
//! The contract is `prototype/native_l1_index/interface.py`. This layer only
//! converts arguments, maps `IndexError` to `ValueError`, and releases the GIL
//! around every call into `index::Index`, which owns all the logic.
//!
//! Inputs are taken as `bytes` (`&[u8]`). `bytes` is immutable, so the slice
//! stays valid and unchanged while the GIL is released; a writable buffer such
//! as `bytearray` could be resized by another thread during the call.

pub mod index;
pub mod probe;

use index::{Index, IndexError};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

fn value_error(e: IndexError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// Map a Python int to a prefix id; ids outside `u32` cannot have been issued.
fn prefix_arg(prefix_id: &Bound<'_, PyAny>) -> PyResult<u32> {
    prefix_id
        .extract::<i64>()
        .ok()
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| value_error(IndexError::UnknownPrefix))
}

fn read_locks_arg(read_locks: i64) -> PyResult<u64> {
    if read_locks < 1 {
        return Err(PyValueError::new_err("read_locks must be >= 1"));
    }
    Ok(read_locks as u64)
}

#[pyclass(frozen, module = "lmcache_l1_index_rs")]
struct L1Index {
    inner: Index,
}

#[pymethods]
impl L1Index {
    #[new]
    fn new(hash_len: i64) -> PyResult<Self> {
        if hash_len < 1 {
            return Err(PyValueError::new_err("hash_len must be >= 1"));
        }
        let hash_len = usize::try_from(hash_len)
            .map_err(|_| PyValueError::new_err("hash_len is too large"))?;
        Ok(L1Index {
            inner: Index::new(hash_len),
        })
    }

    fn intern_prefix(&self, py: Python<'_>, prefix: &[u8]) -> u32 {
        py.allow_threads(|| self.inner.intern_prefix(prefix))
    }

    fn reserve_write<'py>(
        &self,
        py: Python<'py>,
        prefix_id: &Bound<'py, PyAny>,
        kv_rank: i64,
        chunk_hashes: &[u8],
        handles: &[u8],
    ) -> PyResult<Bound<'py, PyBytes>> {
        let pid = prefix_arg(prefix_id)?;
        let status = py
            .allow_threads(|| {
                self.inner
                    .reserve_write(pid, kv_rank, chunk_hashes, handles)
            })
            .map_err(value_error)?;
        Ok(PyBytes::new(py, &status))
    }

    fn finish_write<'py>(
        &self,
        py: Python<'py>,
        prefix_id: &Bound<'py, PyAny>,
        kv_rank: i64,
        chunk_hashes: &[u8],
    ) -> PyResult<Bound<'py, PyBytes>> {
        let pid = prefix_arg(prefix_id)?;
        let status = py
            .allow_threads(|| self.inner.finish_write(pid, kv_rank, chunk_hashes))
            .map_err(value_error)?;
        Ok(PyBytes::new(py, &status))
    }

    #[pyo3(signature = (prefix_id, kv_rank, chunk_hashes, read_locks = 1))]
    fn reserve_read<'py>(
        &self,
        py: Python<'py>,
        prefix_id: &Bound<'py, PyAny>,
        kv_rank: i64,
        chunk_hashes: &[u8],
        read_locks: i64,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let pid = prefix_arg(prefix_id)?;
        let locks = read_locks_arg(read_locks)?;
        let (status, handles) = py
            .allow_threads(|| self.inner.reserve_read(pid, kv_rank, chunk_hashes, locks))
            .map_err(value_error)?;
        Ok((PyBytes::new(py, &status), PyBytes::new(py, &handles)))
    }

    fn unsafe_read<'py>(
        &self,
        py: Python<'py>,
        prefix_id: &Bound<'py, PyAny>,
        kv_rank: i64,
        chunk_hashes: &[u8],
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let pid = prefix_arg(prefix_id)?;
        let (status, handles) = py
            .allow_threads(|| self.inner.unsafe_read(pid, kv_rank, chunk_hashes))
            .map_err(value_error)?;
        Ok((PyBytes::new(py, &status), PyBytes::new(py, &handles)))
    }

    #[pyo3(signature = (prefix_id, kv_rank, chunk_hashes, read_locks = 1))]
    fn finish_read<'py>(
        &self,
        py: Python<'py>,
        prefix_id: &Bound<'py, PyAny>,
        kv_rank: i64,
        chunk_hashes: &[u8],
        read_locks: i64,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let pid = prefix_arg(prefix_id)?;
        let locks = read_locks_arg(read_locks)?;
        let status = py
            .allow_threads(|| self.inner.finish_read(pid, kv_rank, chunk_hashes, locks))
            .map_err(value_error)?;
        Ok(PyBytes::new(py, &status))
    }

    fn touch(
        &self,
        py: Python<'_>,
        prefix_id: &Bound<'_, PyAny>,
        kv_rank: i64,
        chunk_hashes: &[u8],
    ) -> PyResult<()> {
        let pid = prefix_arg(prefix_id)?;
        py.allow_threads(|| self.inner.touch(pid, kv_rank, chunk_hashes))
            .map_err(value_error)
    }

    fn evict<'py>(&self, py: Python<'py>, max_count: i64) -> PyResult<Bound<'py, PyBytes>> {
        if max_count < 0 {
            return Err(PyValueError::new_err("max_count must be >= 0"));
        }
        let max_count = usize::try_from(max_count).unwrap_or(usize::MAX);
        let handles = py.allow_threads(|| self.inner.evict(max_count));
        Ok(PyBytes::new(py, &handles))
    }

    fn resident_count(&self, py: Python<'_>) -> usize {
        py.allow_threads(|| self.inner.resident_count())
    }

    fn staged_count(&self, py: Python<'_>) -> usize {
        py.allow_threads(|| self.inner.staged_count())
    }
}

#[pymodule]
fn lmcache_l1_index_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<L1Index>()?;
    m.add_function(wrap_pyfunction!(probe::ttl_lock_probe, m)?)?;
    Ok(())
}
