// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust core of the L1 index. No Python types appear here, so the whole
//! state machine is covered by `cargo test` without an interpreter.
//!
//! Locking design:
//! - Keys live in `NUM_SHARDS` independent shards, each behind its own
//!   `parking_lot::Mutex` and padded to its own cache lines. A key's shard
//!   comes from bits 32..38 of its hash, so two threads touching different
//!   keys almost never contend. Each key is hashed exactly once per call; the
//!   same hash picks the shard and probes the shard's `HashTable`.
//! - A batch is bucketed by shard (stable counting sort) and each shard is
//!   locked once per batch, so a 256-key batch takes at most 64 lock
//!   acquisitions instead of 256. Keys in one shard keep their batch order,
//!   so a duplicated key sees its earlier occurrence.
//! - LRU: every "mark most recently used" gets a tick from one global
//!   `AtomicU64`. A batch reserves `n` consecutive ticks up front and key `i`
//!   uses `base + i`, so batch order is LRU order. Each shard keeps a log of
//!   `(tick, slot)` sorted by tick with lazy deletion (see `Shard`): a move
//!   is one append instead of an unlink and relink, which in a first version
//!   with a doubly linked list cost two random cache misses per key and
//!   capped 8-thread throughput at a third of what the table alone reaches.
//!   `evict` merges the shards' log heads by tick (see `Index::evict`),
//!   which is exact with one caller.

use foldhash::fast::RandomState;
use hashbrown::HashTable;
use parking_lot::{Mutex, RwLock};
use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

pub const SUCCESS: u8 = 0;
pub const KEY_NOT_EXIST: u8 = 1;
pub const KEY_NOT_READABLE: u8 = 2;
pub const KEY_NOT_WRITABLE: u8 = 3;
pub const KEY_IN_WRONG_STATE: u8 = 4;

const NUM_SHARDS: usize = 64;
/// hashbrown uses the low bits of the hash for the bucket and the top 7 bits
/// for the control tag; taking the shard from the middle keeps both intact.
const SHARD_SHIFT: u32 = 32;
const NIL: u32 = u32::MAX;

/// Argument errors; the Python layer maps every variant to `ValueError`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexError {
    UnknownPrefix,
    BadHashesLen,
    BadHandlesLen,
}

impl fmt::Display for IndexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            IndexError::UnknownPrefix => "unknown prefix_id",
            IndexError::BadHashesLen => "chunk_hashes length is not a multiple of hash_len",
            IndexError::BadHandlesLen => "handles must hold exactly one uint64 per key",
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum State {
    Free,
    Staged,
    Resident,
}

#[derive(Clone, Copy, Debug)]
struct Slot {
    hash: u64,
    handle: u64,
    /// Tick of the latest "most recently used" mark; only the LRU log entry
    /// carrying this tick is live.
    tick: u64,
    read_locks: u64,
    kv_rank: i64,
    prefix_id: u32,
    /// Free-list link while the slot is free.
    next_free: u32,
    state: State,
}

/// One shard: a hash table of slot indices, a slab of slots, the chunk-hash
/// bytes of each slot (fixed `hash_len` per slot, so no per-key allocation),
/// and the LRU log.
///
/// The LRU log is a deque of `(tick, slot)` sorted by tick. Marking a slot
/// most recently used stores the new tick in the slot and appends an entry;
/// the slot's older entries go stale (their tick no longer matches), as do
/// entries of slots that are evicted or reused. Stale entries are skipped by
/// `evict` and dropped by `compact`, which runs once the log is twice the
/// shard's resident count, so its cost is amortized over the appends that
/// grew the log. Compared with a doubly linked list this turns the random
/// `prev`/`next` cache misses on every move into one sequential append.
struct Shard {
    hash_len: usize,
    table: HashTable<u32>,
    slots: Vec<Slot>,
    chunks: Vec<u8>,
    free_head: u32,
    lru: VecDeque<(u64, u32)>,
    resident: usize,
}

impl Shard {
    fn new(hash_len: usize) -> Self {
        Shard {
            hash_len,
            table: HashTable::new(),
            slots: Vec::new(),
            chunks: Vec::new(),
            free_head: NIL,
            lru: VecDeque::new(),
            resident: 0,
        }
    }

    fn find(&self, hash: u64, prefix_id: u32, kv_rank: i64, chunk: &[u8]) -> Option<u32> {
        let hl = self.hash_len;
        let slots = &self.slots;
        let chunks = &self.chunks;
        self.table
            .find(hash, |&i| {
                let s = &slots[i as usize];
                let off = i as usize * hl;
                s.hash == hash
                    && s.prefix_id == prefix_id
                    && s.kv_rank == kv_rank
                    && chunks[off..off + hl] == *chunk
            })
            .copied()
    }

    fn resident(&self, idx: Option<u32>) -> Option<u32> {
        idx.filter(|&i| self.slots[i as usize].state == State::Resident)
    }

    /// Allocate a slot for a new staged key and insert it into the table.
    fn insert_staged(
        &mut self,
        hash: u64,
        prefix_id: u32,
        kv_rank: i64,
        chunk: &[u8],
        handle: u64,
    ) {
        let slot = Slot {
            hash,
            handle,
            tick: 0,
            read_locks: 0,
            kv_rank,
            prefix_id,
            next_free: NIL,
            state: State::Staged,
        };
        let hl = self.hash_len;
        let idx = if self.free_head != NIL {
            let idx = self.free_head;
            self.free_head = self.slots[idx as usize].next_free;
            self.slots[idx as usize] = slot;
            let off = idx as usize * hl;
            self.chunks[off..off + hl].copy_from_slice(chunk);
            idx
        } else {
            let idx = u32::try_from(self.slots.len())
                .ok()
                .filter(|&i| i != NIL)
                .expect("more than 2^32 - 1 keys in one shard");
            self.slots.push(slot);
            self.chunks.extend_from_slice(chunk);
            idx
        };
        let slots = &self.slots;
        self.table
            .insert_unique(hash, idx, |&i| slots[i as usize].hash);
    }

    /// Turn a staged slot resident and mark it most recently used.
    fn admit(&mut self, idx: u32, tick: u64) {
        let s = &mut self.slots[idx as usize];
        s.state = State::Resident;
        s.read_locks = 0;
        self.resident += 1;
        self.mark_used(idx, tick);
    }

    /// Give a resident slot a new tick and log it.
    fn mark_used(&mut self, idx: u32, tick: u64) {
        self.slots[idx as usize].tick = tick;
        // With one caller ticks only grow and this is a plain push; a racing
        // batch that reserved earlier ticks lands a few entries from the end.
        let mut pos = self.lru.len();
        while pos > 0 && self.lru[pos - 1].0 > tick {
            pos -= 1;
        }
        self.lru.insert(pos, (tick, idx));
        if self.lru.len() > 2 * self.resident + 64 {
            self.compact();
        }
    }

    fn is_live(&self, (tick, idx): (u64, u32)) -> bool {
        let s = &self.slots[idx as usize];
        s.state == State::Resident && s.tick == tick
    }

    fn compact(&mut self) {
        let mut lru = std::mem::take(&mut self.lru);
        lru.retain(|&e| self.is_live(e));
        self.lru = lru;
    }

    /// Remove a resident slot from the table and free it; its log entries go
    /// stale.
    fn remove_resident(&mut self, idx: u32) {
        let hash = self.slots[idx as usize].hash;
        match self.table.find_entry(hash, |&i| i == idx) {
            Ok(entry) => {
                entry.remove();
            }
            Err(_) => unreachable!("resident slot {idx} missing from its table"),
        }
        let s = &mut self.slots[idx as usize];
        s.state = State::Free;
        s.next_free = self.free_head;
        self.free_head = idx;
        self.resident -= 1;
    }

    /// Append up to `per` of the oldest unlocked live entries to `out`, and
    /// return the tick of the next one held back, if any. Stale entries at
    /// the front are dropped on the way.
    fn oldest_unlocked(
        &mut self,
        shard: usize,
        per: usize,
        out: &mut Vec<(u64, usize, u32)>,
    ) -> Option<u64> {
        while let Some(&front) = self.lru.front() {
            if self.is_live(front) {
                break;
            }
            self.lru.pop_front();
        }
        let mut taken = 0;
        for &(tick, idx) in self.lru.iter() {
            if !self.is_live((tick, idx)) || self.slots[idx as usize].read_locks > 0 {
                continue;
            }
            if taken == per {
                return Some(tick);
            }
            out.push((tick, shard, idx));
            taken += 1;
        }
        None
    }
}

/// Keeps each shard's mutex on its own cache lines (128 B covers the
/// adjacent-line prefetcher on x86 and the 128 B lines on Apple silicon).
#[repr(align(128))]
struct Padded<T>(T);

pub struct Index {
    hash_len: usize,
    hasher: RandomState,
    shards: Box<[Padded<Mutex<Shard>>]>,
    prefixes: RwLock<HashMap<Box<[u8]>, u32>>,
    num_prefixes: AtomicU32,
    clock: AtomicU64,
    resident: AtomicUsize,
    staged: AtomicUsize,
}

impl Index {
    /// Create an empty index. `hash_len` must be >= 1 (checked by the caller).
    pub fn new(hash_len: usize) -> Self {
        assert!(hash_len >= 1);
        Index {
            hash_len,
            hasher: RandomState::default(),
            shards: (0..NUM_SHARDS)
                .map(|_| Padded(Mutex::new(Shard::new(hash_len))))
                .collect(),
            prefixes: RwLock::new(HashMap::new()),
            num_prefixes: AtomicU32::new(0),
            // Tick 0 is never handed out, so a fresh slot's tick never matches.
            clock: AtomicU64::new(1),
            resident: AtomicUsize::new(0),
            staged: AtomicUsize::new(0),
        }
    }

    pub fn intern_prefix(&self, prefix: &[u8]) -> u32 {
        if let Some(&id) = self.prefixes.read().get(prefix) {
            return id;
        }
        let mut map = self.prefixes.write();
        if let Some(&id) = map.get(prefix) {
            return id;
        }
        let id = u32::try_from(map.len()).expect("more than 2^32 prefixes");
        map.insert(prefix.into(), id);
        // Published after the insert so a validated id is always in the map.
        self.num_prefixes.store(id + 1, Ordering::Release);
        id
    }

    /// Check a batch's arguments; returns the number of keys.
    pub fn check_batch(
        &self,
        prefix_id: u32,
        chunk_hashes: &[u8],
        handles: Option<&[u8]>,
    ) -> Result<usize, IndexError> {
        if prefix_id >= self.num_prefixes.load(Ordering::Acquire) {
            return Err(IndexError::UnknownPrefix);
        }
        if !chunk_hashes.len().is_multiple_of(self.hash_len) {
            return Err(IndexError::BadHashesLen);
        }
        let n = chunk_hashes.len() / self.hash_len;
        if let Some(h) = handles {
            if h.len() != n * 8 {
                return Err(IndexError::BadHandlesLen);
            }
        }
        Ok(n)
    }

    pub fn reserve_write(
        &self,
        prefix_id: u32,
        kv_rank: i64,
        chunk_hashes: &[u8],
        handles: &[u8],
    ) -> Result<Vec<u8>, IndexError> {
        let n = self.check_batch(prefix_id, chunk_hashes, Some(handles))?;
        let mut status = vec![SUCCESS; n];
        self.run_batch(prefix_id, kv_rank, chunk_hashes, |sh, i, hash, chunk| {
            if sh.find(hash, prefix_id, kv_rank, chunk).is_some() {
                status[i] = KEY_NOT_WRITABLE;
                return;
            }
            let handle = read_handle(handles, i);
            sh.insert_staged(hash, prefix_id, kv_rank, chunk, handle);
            self.staged.fetch_add(1, Ordering::Relaxed);
        });
        Ok(status)
    }

    pub fn finish_write(
        &self,
        prefix_id: u32,
        kv_rank: i64,
        chunk_hashes: &[u8],
    ) -> Result<Vec<u8>, IndexError> {
        let n = self.check_batch(prefix_id, chunk_hashes, None)?;
        let mut status = vec![SUCCESS; n];
        let base = self.reserve_ticks(n);
        self.run_batch(prefix_id, kv_rank, chunk_hashes, |sh, i, hash, chunk| {
            let found = sh
                .find(hash, prefix_id, kv_rank, chunk)
                .filter(|&s| sh.slots[s as usize].state == State::Staged);
            let Some(idx) = found else {
                status[i] = KEY_NOT_EXIST;
                return;
            };
            sh.admit(idx, base + i as u64);
            self.staged.fetch_sub(1, Ordering::Relaxed);
            self.resident.fetch_add(1, Ordering::Relaxed);
        });
        Ok(status)
    }

    pub fn reserve_read(
        &self,
        prefix_id: u32,
        kv_rank: i64,
        chunk_hashes: &[u8],
        read_locks: u64,
    ) -> Result<(Vec<u8>, Vec<u8>), IndexError> {
        let n = self.check_batch(prefix_id, chunk_hashes, None)?;
        let mut status = vec![SUCCESS; n];
        let mut handles = vec![0u8; n * 8];
        let base = self.reserve_ticks(n);
        self.run_batch(prefix_id, kv_rank, chunk_hashes, |sh, i, hash, chunk| {
            let Some(idx) = sh.resident(sh.find(hash, prefix_id, kv_rank, chunk)) else {
                status[i] = KEY_NOT_EXIST;
                return;
            };
            let s = &mut sh.slots[idx as usize];
            s.read_locks = s.read_locks.saturating_add(read_locks);
            write_handle(&mut handles, i, s.handle);
            sh.mark_used(idx, base + i as u64);
        });
        Ok((status, handles))
    }

    pub fn unsafe_read(
        &self,
        prefix_id: u32,
        kv_rank: i64,
        chunk_hashes: &[u8],
    ) -> Result<(Vec<u8>, Vec<u8>), IndexError> {
        let n = self.check_batch(prefix_id, chunk_hashes, None)?;
        let mut status = vec![SUCCESS; n];
        let mut handles = vec![0u8; n * 8];
        self.run_batch(prefix_id, kv_rank, chunk_hashes, |sh, i, hash, chunk| {
            let Some(idx) = sh.resident(sh.find(hash, prefix_id, kv_rank, chunk)) else {
                status[i] = KEY_NOT_EXIST;
                return;
            };
            let s = &sh.slots[idx as usize];
            if s.read_locks == 0 {
                status[i] = KEY_NOT_READABLE;
            } else {
                write_handle(&mut handles, i, s.handle);
            }
        });
        Ok((status, handles))
    }

    pub fn finish_read(
        &self,
        prefix_id: u32,
        kv_rank: i64,
        chunk_hashes: &[u8],
        read_locks: u64,
    ) -> Result<Vec<u8>, IndexError> {
        let n = self.check_batch(prefix_id, chunk_hashes, None)?;
        let mut status = vec![SUCCESS; n];
        self.run_batch(prefix_id, kv_rank, chunk_hashes, |sh, i, hash, chunk| {
            let Some(idx) = sh.resident(sh.find(hash, prefix_id, kv_rank, chunk)) else {
                status[i] = KEY_NOT_EXIST;
                return;
            };
            let s = &mut sh.slots[idx as usize];
            if s.read_locks == 0 {
                status[i] = KEY_IN_WRONG_STATE;
            } else {
                s.read_locks = s.read_locks.saturating_sub(read_locks);
            }
        });
        Ok(status)
    }

    pub fn touch(
        &self,
        prefix_id: u32,
        kv_rank: i64,
        chunk_hashes: &[u8],
    ) -> Result<(), IndexError> {
        let n = self.check_batch(prefix_id, chunk_hashes, None)?;
        let base = self.reserve_ticks(n);
        self.run_batch(prefix_id, kv_rank, chunk_hashes, |sh, i, hash, chunk| {
            if let Some(idx) = sh.resident(sh.find(hash, prefix_id, kv_rank, chunk)) {
                sh.mark_used(idx, base + i as u64);
            }
        });
        Ok(())
    }

    /// Remove up to `max_count` unlocked resident keys, oldest tick first.
    ///
    /// Each round locks every shard in turn and copies out up to `per` of its
    /// oldest unlocked entries. A shard that had more unlocked entries than it
    /// gave sets `limit` to the tick of the first one it held back; only
    /// candidates older than the smallest such `limit` are certainly among the
    /// globally oldest, so only those are taken this round. The removal pass
    /// re-checks each candidate under its shard lock (still resident, same
    /// tick, no read lock), so a key touched or locked in between survives.
    /// With one caller nothing changes in between and the order is exact.
    pub fn evict(&self, max_count: usize) -> Vec<u8> {
        let mut evicted: Vec<(u64, u64)> = Vec::new();
        let mut cands: Vec<(u64, usize, u32)> = Vec::new();
        while evicted.len() < max_count {
            let want = max_count - evicted.len();
            let per = (want.div_ceil(NUM_SHARDS) * 2).clamp(1, 64).min(want);
            let mut limit = u64::MAX;
            cands.clear();
            for (si, shard) in self.shards.iter().enumerate() {
                if let Some(held_back) = shard.0.lock().oldest_unlocked(si, per, &mut cands) {
                    limit = limit.min(held_back);
                }
            }
            cands.sort_unstable_by_key(|c| c.0);
            let take = cands.partition_point(|c| c.0 < limit).min(want);
            if take == 0 {
                break;
            }
            let chosen = &mut cands[..take];
            chosen.sort_unstable_by_key(|c| (c.1, c.0));
            let before = evicted.len();
            let mut i = 0;
            while i < chosen.len() {
                let si = chosen[i].1;
                let mut sh = self.shards[si].0.lock();
                while i < chosen.len() && chosen[i].1 == si {
                    let (tick, _, idx) = chosen[i];
                    let s = sh.slots[idx as usize];
                    if s.state == State::Resident && s.tick == tick && s.read_locks == 0 {
                        sh.remove_resident(idx);
                        self.resident.fetch_sub(1, Ordering::Relaxed);
                        evicted.push((tick, s.handle));
                    }
                    i += 1;
                }
            }
            if evicted.len() == before {
                break;
            }
        }
        evicted.sort_unstable_by_key(|e| e.0);
        let mut out = Vec::with_capacity(evicted.len() * 8);
        for (_, handle) in evicted {
            out.extend_from_slice(&handle.to_ne_bytes());
        }
        out
    }

    pub fn resident_count(&self) -> usize {
        self.resident.load(Ordering::Relaxed)
    }

    pub fn staged_count(&self) -> usize {
        self.staged.load(Ordering::Relaxed)
    }

    fn hash_key(&self, prefix_id: u32, kv_rank: i64, chunk: &[u8]) -> u64 {
        let mut h = self.hasher.build_hasher();
        h.write_u32(prefix_id);
        h.write_i64(kv_rank);
        h.write(chunk);
        h.finish()
    }

    fn reserve_ticks(&self, n: usize) -> u64 {
        self.clock.fetch_add(n as u64, Ordering::Relaxed)
    }

    /// Hash every key once, bucket the keys by shard (stable, so batch order
    /// is kept within a shard), then lock each touched shard once and call
    /// `f(shard, key_index, hash, chunk)` for its keys in batch order.
    fn run_batch<F>(&self, prefix_id: u32, kv_rank: i64, chunk_hashes: &[u8], mut f: F)
    where
        F: FnMut(&mut Shard, usize, u64, &[u8]),
    {
        let hl = self.hash_len;
        let n = chunk_hashes.len() / hl;
        if n == 1 {
            let hash = self.hash_key(prefix_id, kv_rank, chunk_hashes);
            let mut sh = self.shards[shard_of(hash)].0.lock();
            f(&mut sh, 0, hash, chunk_hashes);
            return;
        }
        let mut hashes = Vec::with_capacity(n);
        let mut starts = [0usize; NUM_SHARDS + 1];
        for chunk in chunk_hashes.chunks_exact(hl) {
            let hash = self.hash_key(prefix_id, kv_rank, chunk);
            starts[shard_of(hash) + 1] += 1;
            hashes.push(hash);
        }
        for s in 0..NUM_SHARDS {
            starts[s + 1] += starts[s];
        }
        let mut fill = starts;
        let mut order = vec![0u32; n];
        for (i, &hash) in hashes.iter().enumerate() {
            let s = shard_of(hash);
            order[fill[s]] = i as u32;
            fill[s] += 1;
        }
        for s in 0..NUM_SHARDS {
            let group = &order[starts[s]..starts[s + 1]];
            if group.is_empty() {
                continue;
            }
            let mut sh = self.shards[s].0.lock();
            for &i in group {
                let i = i as usize;
                f(&mut sh, i, hashes[i], &chunk_hashes[i * hl..(i + 1) * hl]);
            }
        }
    }
}

fn shard_of(hash: u64) -> usize {
    ((hash >> SHARD_SHIFT) as usize) & (NUM_SHARDS - 1)
}

fn read_handle(handles: &[u8], i: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&handles[i * 8..i * 8 + 8]);
    u64::from_ne_bytes(b)
}

fn write_handle(out: &mut [u8], i: usize, handle: u64) {
    out[i * 8..i * 8 + 8].copy_from_slice(&handle.to_ne_bytes());
}

#[cfg(test)]
mod tests;
