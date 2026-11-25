// SPDX-License-Identifier: Apache-2.0
//! Throwaway scaling probe without Python: same workload as the smoke-level
//! Python check (1M keys, 256-key reserve_read + finish_read batches).
use lmcache_l1_index_rs::index::Index;
use std::sync::Arc;
use std::time::Instant;

fn main() {
    const HL: usize = 32;
    const N: usize = 1 << 20;
    const B: usize = 256;
    let ix = Arc::new(Index::new(HL));
    let p = ix.intern_prefix(b"x");
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut all = vec![0u8; N * HL];
    for b in all.chunks_mut(8) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        b.copy_from_slice(&state.to_le_bytes()[..b.len()]);
    }
    let all = Arc::new(all);
    for c in all.chunks(B * HL) {
        ix.reserve_write(p, 0, c, &vec![1u8; c.len() / HL * 8])
            .unwrap();
        ix.finish_write(p, 0, c).unwrap();
    }
    for nth in [1usize, 2, 4, 8] {
        let iters = 8000 / nth;
        let t = Instant::now();
        let hs: Vec<_> = (0..nth)
            .map(|tid| {
                let ix = Arc::clone(&ix);
                let all = Arc::clone(&all);
                std::thread::spawn(move || {
                    let nb = N / B;
                    for j in 0..iters {
                        let b = (tid * 7919 + j * nth + tid) % nb;
                        let ks = &all[b * B * HL..(b + 1) * B * HL];
                        ix.reserve_read(p, 0, ks, 1).unwrap();
                        ix.finish_read(p, 0, ks, 1).unwrap();
                    }
                })
            })
            .collect();
        hs.into_iter().for_each(|h| h.join().unwrap());
        let dt = t.elapsed().as_secs_f64();
        println!(
            "{nth} threads: {:.1} M key-ops/s",
            (iters * nth * B * 2) as f64 / dt / 1e6
        );
    }
}
