// SPDX-License-Identifier: Apache-2.0

//! Internal tests of the sharded LRU. The Python contract suite lives with the
//! testbed session; these cover what that suite cannot see: the tick-sorted
//! per-shard lists, the cross-shard merge in `evict`, and slot reuse.

use super::*;
use std::sync::Arc;
use std::thread;

const HL: usize = 8;

fn keys(range: std::ops::Range<u64>) -> Vec<u8> {
    range.flat_map(|k| k.to_le_bytes()).collect()
}

fn handles(range: std::ops::Range<u64>) -> Vec<u8> {
    range.flat_map(|k| (k + 1000).to_ne_bytes()).collect()
}

fn decode(b: &[u8]) -> Vec<u64> {
    b.as_chunks::<8>()
        .0
        .iter()
        .map(|c| u64::from_ne_bytes(*c))
        .collect()
}

fn admit(ix: &Index, pid: u32, range: std::ops::Range<u64>) {
    let k = keys(range.clone());
    assert!(ix
        .reserve_write(pid, 0, &k, &handles(range))
        .unwrap()
        .iter()
        .all(|&s| s == SUCCESS));
    assert!(ix
        .finish_write(pid, 0, &k)
        .unwrap()
        .iter()
        .all(|&s| s == SUCCESS));
}

/// Every shard's LRU log must be sorted by tick and hold exactly one live
/// entry per resident slot.
fn check_lists(ix: &Index) {
    let mut total = 0;
    for shard in ix.shards.iter() {
        let sh = shard.0.lock();
        let ticks: Vec<u64> = sh.lru.iter().map(|e| e.0).collect();
        assert!(
            ticks.windows(2).all(|w| w[0] < w[1]),
            "LRU log out of tick order"
        );
        let mut live: Vec<u32> = sh
            .lru
            .iter()
            .filter(|&&e| sh.is_live(e))
            .map(|e| e.1)
            .collect();
        live.sort_unstable();
        let resident: Vec<u32> = (0..sh.slots.len() as u32)
            .filter(|&i| sh.slots[i as usize].state == State::Resident)
            .collect();
        assert_eq!(live, resident);
        assert_eq!(sh.resident, resident.len());
        total += resident.len();
    }
    assert_eq!(total, ix.resident_count());
}

#[test]
fn evict_merges_shards_in_exact_lru_order() {
    let ix = Index::new(HL);
    let pid = ix.intern_prefix(b"m");
    // 1000 keys spread over all 64 shards, admitted in one batch.
    admit(&ix, pid, 0..1000);
    // Touch every third key, in reverse order, so the oldest are the rest.
    let touched: Vec<u64> = (0..1000).filter(|k| k % 3 == 0).rev().collect();
    let tk: Vec<u8> = touched.iter().flat_map(|k| k.to_le_bytes()).collect();
    ix.touch(pid, 0, &tk).unwrap();
    check_lists(&ix);

    let mut expected: Vec<u64> = (0..1000).filter(|k| k % 3 != 0).collect();
    expected.extend(touched.iter().copied());
    let expected: Vec<u64> = expected.iter().map(|k| k + 1000).collect();

    // Evict in uneven pieces to exercise the `limit` cut between rounds.
    let mut got = Vec::new();
    for n in [1, 7, 300, 2, 1000] {
        got.extend(decode(&ix.evict(n)));
        check_lists(&ix);
    }
    assert_eq!(got, expected);
    assert_eq!(ix.resident_count(), 0);
}

#[test]
fn evict_skips_read_locked_and_staged() {
    let ix = Index::new(HL);
    let pid = ix.intern_prefix(b"m");
    admit(&ix, pid, 0..10);
    ix.reserve_write(pid, 0, &keys(10..12), &handles(10..12))
        .unwrap();
    // Lock the two oldest; reserve_read also makes them most recently used,
    // so release them and re-touch the rest to put the locked keys first again.
    ix.reserve_read(pid, 0, &keys(0..2), 1).unwrap();
    ix.touch(pid, 0, &keys(2..10)).unwrap();
    assert_eq!(decode(&ix.evict(100)), (1002..1010).collect::<Vec<_>>());
    assert_eq!(ix.resident_count(), 2);
    assert_eq!(ix.staged_count(), 2);
    ix.finish_read(pid, 0, &keys(0..2), 1).unwrap();
    assert_eq!(decode(&ix.evict(100)), vec![1000, 1001]);
    check_lists(&ix);
}

#[test]
fn freed_slots_are_reused_without_stale_matches() {
    let ix = Index::new(HL);
    let pid = ix.intern_prefix(b"m");
    // Same keys every round: each shard needs as many slots as in round one,
    // so the slab must not grow after the first round.
    for _ in 0..5 {
        admit(&ix, pid, 0..100);
        assert_eq!(ix.evict(100).len(), 800);
        // The evicted keys must be gone, not found through a freed slot.
        let (st, _) = ix.reserve_read(pid, 0, &keys(0..100), 1).unwrap();
        assert!(st.iter().all(|&s| s == KEY_NOT_EXIST));
    }
    let slots: usize = ix.shards.iter().map(|s| s.0.lock().slots.len()).sum();
    assert_eq!(slots, 100);
}

#[test]
fn keys_differ_by_prefix_and_rank() {
    let ix = Index::new(HL);
    let a = ix.intern_prefix(b"a");
    let b = ix.intern_prefix(b"b");
    assert_eq!(ix.intern_prefix(b"a"), a);
    let k = keys(0..1);
    let h = handles(0..1);
    for (pid, rank) in [(a, 0), (a, 1), (b, 0)] {
        assert_eq!(ix.reserve_write(pid, rank, &k, &h).unwrap(), vec![SUCCESS]);
    }
    assert_eq!(
        ix.reserve_write(a, 1, &k, &h).unwrap(),
        vec![KEY_NOT_WRITABLE]
    );
    assert_eq!(ix.staged_count(), 3);
    assert_eq!(ix.check_batch(2, &k, None), Err(IndexError::UnknownPrefix));
}

#[test]
fn concurrent_callers_keep_lists_consistent() {
    let ix = Arc::new(Index::new(HL));
    let pid = ix.intern_prefix(b"m");
    let workers: Vec<_> = (0..8u64)
        .map(|t| {
            let ix = Arc::clone(&ix);
            thread::spawn(move || {
                let mut evicted = 0;
                for round in 0..50u64 {
                    let base = (t * 50 + round) * 64;
                    let k = keys(base..base + 64);
                    ix.reserve_write(pid, 0, &k, &handles(base..base + 64))
                        .unwrap();
                    ix.finish_write(pid, 0, &k).unwrap();
                    ix.reserve_read(pid, 0, &k, 1).unwrap();
                    ix.touch(pid, 0, &keys(0..256)).unwrap();
                    ix.finish_read(pid, 0, &k, 1).unwrap();
                    evicted += ix.evict(32).len() / 8;
                }
                evicted
            })
        })
        .collect();
    let evicted: usize = workers.into_iter().map(|w| w.join().unwrap()).sum();
    check_lists(&ix);
    let rest = ix.resident_count();
    assert_eq!(ix.evict(usize::MAX).len(), rest * 8);
    assert_eq!(evicted + rest, 8 * 50 * 64);
    assert_eq!(ix.staged_count(), 0);
}
