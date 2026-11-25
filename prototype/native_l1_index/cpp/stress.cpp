// SPDX-License-Identifier: Apache-2.0
//
// Multi-threaded stress of the C++ L1 index core, built without Python so it
// runs cleanly under ThreadSanitizer and AddressSanitizer:
//
//   c++ -std=c++20 -O1 -g -fsanitize=thread -Icsrc/l1_index \
//       csrc/l1_index/l1_index.cpp prototype/native_l1_index/cpp/stress.cpp
//
// Phase 1 (single thread): exact LRU order across shards against a reference.
// Phase 2 (many threads): every op on a small shared key space, plus evictors;
// checks conservation of handles at the end.

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <random>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "l1_index.h"

using lmcache::l1_index::KeyBatch;
using lmcache::l1_index::L1Index;
using lmcache::l1_index::Status;

namespace {

constexpr int64_t kHashLen = 16;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, \
                   #cond);                                                 \
      std::abort();                                                        \
    }                                                                      \
  } while (0)

std::vector<uint8_t> Keys(const std::vector<uint64_t>& ids) {
  std::vector<uint8_t> out(ids.size() * kHashLen, 0);
  for (size_t i = 0; i < ids.size(); ++i) {
    std::memcpy(out.data() + i * kHashLen, &ids[i], sizeof(uint64_t));
  }
  return out;
}

std::vector<uint8_t> Handles(const std::vector<uint64_t>& hs) {
  std::vector<uint8_t> out(hs.size() * 8);
  std::memcpy(out.data(), hs.data(), out.size());
  return out;
}

uint64_t HandleAt(const std::vector<uint8_t>& b, size_t i) {
  uint64_t h;
  std::memcpy(&h, b.data() + i * 8, 8);
  return h;
}

void ExactLruOrder() {
  L1Index idx(kHashLen);
  const uint64_t p = idx.InternPrefix("p");
  constexpr uint64_t kN = 5000;
  std::vector<uint64_t> ids(kN);
  for (uint64_t i = 0; i < kN; ++i) ids[i] = i;
  auto k = Keys(ids);
  std::vector<uint8_t> st(kN), hout(kN * 8);
  idx.ReserveWrite({p, 0, k.data(), kN}, Handles(ids).data(), st.data());
  idx.FinishWrite({p, 0, k.data(), kN}, st.data());

  // Reference LRU: list front is oldest.
  std::list<uint64_t> ref(ids.begin(), ids.end());
  std::unordered_map<uint64_t, std::list<uint64_t>::iterator> pos;
  for (auto it = ref.begin(); it != ref.end(); ++it) pos[*it] = it;
  std::mt19937_64 rng(7);
  std::unordered_set<uint64_t> locked;
  for (int round = 0; round < 2000; ++round) {
    std::vector<uint64_t> b;
    for (int j = 0; j < 8; ++j) b.push_back(rng() % kN);
    auto kb = Keys(b);
    const bool lock = round % 50 == 0;
    if (lock) {
      idx.ReserveRead({p, 0, kb.data(), b.size()}, 1, st.data(), hout.data());
      locked.insert(b.begin(), b.end());
    } else {
      idx.Touch({p, 0, kb.data(), b.size()});
    }
    for (uint64_t id : b) {
      ref.splice(ref.end(), ref, pos[id]);
    }
  }
  std::vector<uint64_t> expect;
  for (uint64_t id : ref) {
    if (!locked.count(id)) expect.push_back(id);
  }
  std::vector<uint64_t> got;
  while (true) {
    auto out = idx.Evict(37);
    if (out.empty()) break;
    got.insert(got.end(), out.begin(), out.end());
  }
  CHECK(got == expect);
  CHECK(idx.ResidentCount() == locked.size());
  std::printf("phase 1: exact LRU over %zu evictions OK\n", got.size());
}

void Concurrent(int num_threads, int iters) {
  L1Index idx(kHashLen);
  std::vector<uint64_t> prefixes = {idx.InternPrefix("a"),
                                    idx.InternPrefix("b")};
  std::atomic<uint64_t> written{0};
  std::atomic<bool> stop{false};
  std::vector<uint64_t> evicted_all;
  std::mutex evicted_mu;

  auto record = [&](const std::vector<uint64_t>& out) {
    std::lock_guard<std::mutex> lock(evicted_mu);
    evicted_all.insert(evicted_all.end(), out.begin(), out.end());
  };

  auto worker = [&](int t) {
    std::mt19937_64 rng(t);
    uint64_t next_handle = (static_cast<uint64_t>(t) + 1) << 40;
    for (int it = 0; it < iters; ++it) {
      const uint64_t p = prefixes[rng() % 2];
      const int64_t rank = static_cast<int64_t>(rng() % 2);
      std::vector<uint64_t> ids(1 + rng() % 16);
      for (auto& id : ids) id = rng() % 512;  // small space: heavy overlap
      auto k = Keys(ids);
      const size_t n = ids.size();
      std::vector<uint8_t> st(n), st2(n), hout(n * 8);
      std::vector<uint64_t> hs(n);
      for (auto& h : hs) h = next_handle++;
      const KeyBatch b{p, rank, k.data(), n};

      idx.ReserveWrite(b, Handles(hs).data(), st.data());
      // Finish only keys this thread staged, so staged count drains to 0.
      for (size_t i = 0; i < n; ++i) {
        if (st[i] == static_cast<uint8_t>(Status::kSuccess)) {
          written.fetch_add(1);
          idx.FinishWrite({p, rank, k.data() + i * kHashLen, 1}, st2.data());
          CHECK(st2[0] == static_cast<uint8_t>(Status::kSuccess));
        }
      }
      const uint64_t r = 1 + rng() % 3;
      idx.ReserveRead(b, r, st.data(), hout.data());
      idx.Touch(b);
      idx.UnsafeRead(b, st2.data(), hout.data());
      // Release exactly what was taken; each key once per success.
      for (size_t i = 0; i < n; ++i) {
        if (st[i] == static_cast<uint8_t>(Status::kSuccess)) {
          CHECK(st2[i] == static_cast<uint8_t>(Status::kSuccess));
          CHECK(HandleAt(hout, i) != 0);
          idx.FinishRead({p, rank, k.data() + i * kHashLen, 1}, r, st2.data());
        }
      }
      (void)idx.ResidentCount();
      (void)idx.StagedCount();
      if (rng() % 8 == 0) record(idx.Evict(rng() % 32));
    }
  };

  auto evictor = [&]() {
    while (!stop.load()) record(idx.Evict(64));
  };

  std::vector<std::thread> threads;
  for (int t = 0; t < num_threads; ++t) threads.emplace_back(worker, t);
  std::thread ev(evictor);
  for (auto& th : threads) th.join();
  stop.store(true);
  ev.join();

  CHECK(idx.StagedCount() == 0);
  const size_t resident = idx.ResidentCount();
  auto rest = idx.Evict(SIZE_MAX);
  CHECK(rest.size() == resident);  // no read lock may remain
  record(rest);
  CHECK(idx.ResidentCount() == 0);
  std::unordered_set<uint64_t> uniq(evicted_all.begin(), evicted_all.end());
  CHECK(uniq.size() == evicted_all.size());
  CHECK(evicted_all.size() == written.load());
  std::printf(
      "phase 2: %d threads x %d iters, %zu objects written/evicted OK\n",
      num_threads, iters, evicted_all.size());
}

}  // namespace

int main(int argc, char** argv) {
  const int threads = argc > 1 ? std::atoi(argv[1]) : 16;
  const int iters = argc > 2 ? std::atoi(argv[2]) : 20000;
  ExactLruOrder();
  Concurrent(threads, iters);
  return 0;
}
