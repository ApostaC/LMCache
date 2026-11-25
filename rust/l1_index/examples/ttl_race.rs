// SPDX-License-Identifier: Apache-2.0
//! Throwaway: race the first two `lock()` calls on a fresh C++ TTLLock and
//! count how often one of them is lost (counter ends at 1, not 2).
use lmcache_l1_index_rs::probe::TtlLock;
use std::sync::{Arc, Barrier};

fn main() {
    let trials = 200_000;
    let mut lost = 0;
    for _ in 0..trials {
        let lock = Arc::new(TtlLock::new(300).unwrap());
        let barrier = Arc::new(Barrier::new(2));
        let t = {
            let (lock, barrier) = (Arc::clone(&lock), Arc::clone(&barrier));
            std::thread::spawn(move || {
                barrier.wait();
                lock.lock();
            })
        };
        barrier.wait();
        lock.lock();
        t.join().unwrap();
        lock.unlock();
        if !lock.is_locked() {
            lost += 1; // two locks, one unlock, yet reported unlocked
        }
    }
    println!("lost a lock in {lost} of {trials} trials");
}
