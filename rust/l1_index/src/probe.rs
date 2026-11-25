// SPDX-License-Identifier: Apache-2.0

//! Part 2 probe: calling existing LMCache C++ from Rust.
//!
//! The L1 memory manager's `AddressManager` is pure Python
//! (`lmcache/v1/memory_management.py`), so there is no native allocator to
//! wrap. The probe uses the smallest C++ class in `csrc/lmcache_native/`,
//! `TTLLock`, which `BaseL1Manager` already uses for every object's read and
//! write lock. `cpp/ttl_lock_ffi.cpp` exposes it through a C ABI and
//! `build.rs` compiles both files; this module is the safe Rust face of it.

use pyo3::exceptions::PyMemoryError;
use pyo3::prelude::*;
use std::ptr::NonNull;
use std::time::Instant;

/// Opaque C++ object; only ever handled behind a pointer.
#[repr(C)]
struct RawTtlLock {
    _private: [u8; 0],
}

extern "C" {
    fn lmc_ttl_lock_new(ttl_second: u32) -> *mut RawTtlLock;
    fn lmc_ttl_lock_free(lock: *mut RawTtlLock);
    fn lmc_ttl_lock_lock(lock: *mut RawTtlLock);
    fn lmc_ttl_lock_unlock(lock: *mut RawTtlLock);
    fn lmc_ttl_lock_is_locked(lock: *const RawTtlLock) -> bool;
    fn lmc_ttl_lock_reset(lock: *mut RawTtlLock);
}

/// Owning handle to a C++ `TTLLock`; frees it on drop.
pub struct TtlLock(NonNull<RawTtlLock>);

// SAFETY: TTLLock keeps its state in std::atomic fields and documents every
// method as thread-safe, so the object may be shared and moved across threads.
unsafe impl Send for TtlLock {}
// SAFETY: as above; all methods only touch atomics through a shared pointer.
unsafe impl Sync for TtlLock {}

impl TtlLock {
    /// Returns `None` if the C++ allocation fails.
    pub fn new(ttl_second: u32) -> Option<Self> {
        // SAFETY: plain constructor call; the shim returns null instead of
        // throwing on allocation failure.
        NonNull::new(unsafe { lmc_ttl_lock_new(ttl_second) }).map(TtlLock)
    }

    pub fn lock(&self) {
        // SAFETY: self.0 is a live TTLLock owned by self; the method is
        // thread-safe and noexcept on the C++ side.
        unsafe { lmc_ttl_lock_lock(self.0.as_ptr()) }
    }

    pub fn unlock(&self) {
        // SAFETY: as in `lock`.
        unsafe { lmc_ttl_lock_unlock(self.0.as_ptr()) }
    }

    pub fn is_locked(&self) -> bool {
        // SAFETY: as in `lock`.
        unsafe { lmc_ttl_lock_is_locked(self.0.as_ptr()) }
    }

    pub fn reset(&self) {
        // SAFETY: as in `lock`.
        unsafe { lmc_ttl_lock_reset(self.0.as_ptr()) }
    }
}

impl Drop for TtlLock {
    fn drop(&mut self) {
        // SAFETY: self.0 came from lmc_ttl_lock_new and is freed exactly once.
        unsafe { lmc_ttl_lock_free(self.0.as_ptr()) }
    }
}

/// Exercise the C++ `TTLLock` from Rust and time the FFI round trip.
///
/// Args:
///     iterations: Number of lock/unlock pairs to time.
///
/// Returns:
///     ``(states, ns_per_pair)``: ``states`` is ``is_locked()`` after
///     new, lock, lock, unlock, unlock, lock, reset (expected
///     ``[False, True, True, True, False, True, False]``), and
///     ``ns_per_pair`` the mean time of one lock + unlock through the FFI.
///
/// Raises:
///     MemoryError: If the C++ object cannot be allocated.
#[pyfunction]
#[pyo3(signature = (iterations = 1_000_000))]
pub fn ttl_lock_probe(py: Python<'_>, iterations: u64) -> PyResult<(Vec<bool>, f64)> {
    py.allow_threads(|| {
        let lock = TtlLock::new(300).ok_or(())?;
        let mut states = vec![lock.is_locked()];
        for step in [
            TtlLock::lock,
            TtlLock::lock,
            TtlLock::unlock,
            TtlLock::unlock,
            TtlLock::lock,
            TtlLock::reset,
        ] {
            step(&lock);
            states.push(lock.is_locked());
        }
        let t = Instant::now();
        for _ in 0..iterations {
            lock.lock();
            lock.unlock();
        }
        let ns = t.elapsed().as_nanos() as f64 / iterations.max(1) as f64;
        Ok((states, ns))
    })
    .map_err(|()| PyMemoryError::new_err("TTLLock allocation failed"))
}

#[cfg(test)]
mod tests {
    use super::TtlLock;
    use std::sync::Arc;

    #[test]
    fn ttl_lock_round_trip_and_threads() {
        let lock = Arc::new(TtlLock::new(300).unwrap());
        assert!(!lock.is_locked());
        let workers: Vec<_> = (0..4)
            .map(|_| {
                let lock = Arc::clone(&lock);
                std::thread::spawn(move || {
                    for _ in 0..10_000 {
                        lock.lock();
                    }
                })
            })
            .collect();
        workers.into_iter().for_each(|w| w.join().unwrap());
        for _ in 0..39_999 {
            lock.unlock();
        }
        assert!(lock.is_locked());
        lock.unlock();
        assert!(!lock.is_locked());
        lock.unlock();
        assert!(!lock.is_locked(), "counter must not go below zero");
    }
}
