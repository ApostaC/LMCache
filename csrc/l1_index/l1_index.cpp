// SPDX-License-Identifier: Apache-2.0

#include "l1_index.h"

#include <cstring>
#include <limits>
#include <queue>
#include <stdexcept>
#include <tuple>

namespace lmcache::l1_index {

namespace {

constexpr uint64_t kSeed0 = 0xa0761d6478bd642full;
constexpr uint64_t kSeed1 = 0xe7037ed1a0b428dbull;
constexpr uint64_t kSeed2 = 0x8ebc6af09c88c6e3ull;

// 64x64 -> 128 multiply folded to 64 bits (wyhash's "mum").
inline uint64_t Mum(uint64_t a, uint64_t b) {
  const __uint128_t r = static_cast<__uint128_t>(a) * b;
  return static_cast<uint64_t>(r) ^ static_cast<uint64_t>(r >> 64);
}

inline uint64_t Load64(const uint8_t* p) {
  uint64_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

// One hash per key over (prefix_id, kv_rank, chunk hash bytes). Used both
// for shard selection (top bits) and as the hash-table hash.
uint64_t HashKey(uint64_t prefix_id, int64_t kv_rank, const uint8_t* p,
                 size_t len) {
  uint64_t h = Mum(prefix_id ^ kSeed0, static_cast<uint64_t>(kv_rank) ^ kSeed1);
  size_t i = 0;
  for (; i + 8 <= len; i += 8) {
    h = Mum(Load64(p + i) ^ kSeed1, h ^ kSeed2);
  }
  if (i < len) {
    uint64_t tail = 0;
    std::memcpy(&tail, p + i, len - i);
    h = Mum(tail ^ kSeed2, h ^ kSeed0);
  }
  return Mum(h ^ len, kSeed1);
}

inline uint64_t SaturatingAdd(uint64_t a, uint64_t b) {
  return a > std::numeric_limits<uint64_t>::max() - b
             ? std::numeric_limits<uint64_t>::max()
             : a + b;
}

inline void StoreHandle(uint8_t* out, size_t i, uint64_t handle) {
  std::memcpy(out + i * sizeof(uint64_t), &handle, sizeof(handle));
}

inline uint8_t S(Status s) { return static_cast<uint8_t>(s); }

}  // namespace

L1Index::L1Index(int64_t hash_len) : hash_len_(static_cast<size_t>(hash_len)) {
  if (hash_len < 1) {
    throw std::invalid_argument("hash_len must be >= 1");
  }
}

uint64_t L1Index::InternPrefix(std::string_view prefix) {
  std::lock_guard<std::mutex> lock(prefix_mu_);
  auto [it, inserted] = prefix_ids_.try_emplace(
      std::string(prefix), num_prefixes_.load(std::memory_order_relaxed));
  if (inserted) {
    num_prefixes_.store(it->second + 1, std::memory_order_release);
  }
  return it->second;
}

bool L1Index::IsKnownPrefix(uint64_t prefix_id) const {
  return prefix_id < num_prefixes_.load(std::memory_order_acquire);
}

L1Index::KeyView L1Index::MakeView(const KeyBatch& batch, size_t i) const {
  const uint8_t* p = batch.hashes + i * hash_len_;
  return KeyView{HashKey(batch.prefix_id, batch.kv_rank, p, hash_len_),
                 batch.prefix_id, batch.kv_rank,
                 std::string_view(reinterpret_cast<const char*>(p), hash_len_)};
}

template <typename Fn>
void L1Index::ForEachKey(const KeyBatch& batch, bool advance_clock, Fn&& fn) {
  const size_t n = batch.n;
  // One atomic RMW per call, not per key, so the clock is not a per-key
  // contention point. Key i of the call gets timestamp ts0 + i.
  const uint64_t ts0 =
      advance_clock ? clock_.fetch_add(n, std::memory_order_relaxed) : 0;

  // Hash every key once, then group key indices by shard (counting sort,
  // stable) so each shard mutex is taken once per call instead of once per
  // key. Keys of one shard keep their batch order, and equal keys always
  // share a shard, so a duplicated key still sees its earlier occurrence.
  std::vector<KeyView> views;
  views.reserve(n);
  std::array<size_t, kNumShards + 1> start{};
  for (size_t i = 0; i < n; ++i) {
    views.push_back(MakeView(batch, i));
    ++start[ShardIndex(views.back().hash) + 1];
  }
  for (size_t s = 0; s < kNumShards; ++s) {
    start[s + 1] += start[s];
  }
  std::vector<size_t> order(n);
  std::array<size_t, kNumShards + 1> fill = start;
  for (size_t i = 0; i < n; ++i) {
    order[fill[ShardIndex(views[i].hash)]++] = i;
  }

  for (size_t s = 0; s < kNumShards; ++s) {
    if (start[s] == start[s + 1]) {
      continue;
    }
    Shard& shard = shards_[s];
    std::lock_guard<std::mutex> lock(shard.mu);
    for (size_t j = start[s]; j < start[s + 1]; ++j) {
      const size_t i = order[j];
      fn(shard, views[i], i, ts0 + i);
    }
  }
}

void L1Index::LruUnlink(Shard& s, Entry* e) {
  (e->prev ? e->prev->next : s.lru_head) = e->next;
  (e->next ? e->next->prev : s.lru_tail) = e->prev;
  e->prev = e->next = nullptr;
}

void L1Index::LruInsertSorted(Shard& s, Entry* e) {
  // Another call may have taken a later timestamp range and reached this
  // shard first; walk back past those few entries to keep the list sorted,
  // which Evict's merge relies on.
  Entry* after = s.lru_tail;
  while (after != nullptr && after->lru_ts > e->lru_ts) {
    after = after->prev;
  }
  e->prev = after;
  e->next = after ? after->next : s.lru_head;
  (e->next ? e->next->prev : s.lru_tail) = e;
  (after ? after->next : s.lru_head) = e;
}

void L1Index::MarkUsed(Shard& s, Entry* e, uint64_t ts) {
  if (ts <= e->lru_ts) {
    // A racing call with a later range already marked it more recent.
    return;
  }
  LruUnlink(s, e);
  e->lru_ts = ts;
  LruInsertSorted(s, e);
}

void L1Index::ReserveWrite(const KeyBatch& batch, const uint8_t* handles_in,
                           uint8_t* status) {
  ForEachKey(batch, /*advance_clock=*/false,
             [&](Shard& s, const KeyView& v, size_t i, uint64_t) {
               if (s.map.find(v) != s.map.end()) {
                 status[i] = S(Status::kKeyNotWritable);
                 return;
               }
               auto [it, inserted] = s.map.emplace(
                   Key{v.hash, v.prefix_id, v.kv_rank, std::string(v.bytes)},
                   Entry{});
               Entry& e = it->second;
               e.handle = Load64(handles_in + i * sizeof(uint64_t));
               e.key = &it->first;
               s.staged.fetch_add(1, std::memory_order_relaxed);
               status[i] = S(Status::kSuccess);
             });
}

void L1Index::FinishWrite(const KeyBatch& batch, uint8_t* status) {
  ForEachKey(batch, /*advance_clock=*/true,
             [&](Shard& s, const KeyView& v, size_t i, uint64_t ts) {
               auto it = s.map.find(v);
               if (it == s.map.end() || it->second.resident) {
                 status[i] = S(Status::kKeyNotExist);
                 return;
               }
               Entry& e = it->second;
               e.resident = true;
               e.lru_ts = ts;
               LruInsertSorted(s, &e);
               s.staged.fetch_sub(1, std::memory_order_relaxed);
               s.resident.fetch_add(1, std::memory_order_relaxed);
               status[i] = S(Status::kSuccess);
             });
}

void L1Index::ReserveRead(const KeyBatch& batch, uint64_t read_locks,
                          uint8_t* status, uint8_t* handles_out) {
  ForEachKey(batch, /*advance_clock=*/true,
             [&](Shard& s, const KeyView& v, size_t i, uint64_t ts) {
               auto it = s.map.find(v);
               if (it == s.map.end() || !it->second.resident) {
                 status[i] = S(Status::kKeyNotExist);
                 StoreHandle(handles_out, i, 0);
                 return;
               }
               Entry& e = it->second;
               e.read_locks = SaturatingAdd(e.read_locks, read_locks);
               MarkUsed(s, &e, ts);
               status[i] = S(Status::kSuccess);
               StoreHandle(handles_out, i, e.handle);
             });
}

void L1Index::UnsafeRead(const KeyBatch& batch, uint8_t* status,
                         uint8_t* handles_out) {
  // A pure lookup: the clock does not move.
  ForEachKey(batch, /*advance_clock=*/false,
             [&](Shard& s, const KeyView& v, size_t i, uint64_t) {
               auto it = s.map.find(v);
               uint64_t handle = 0;
               if (it == s.map.end() || !it->second.resident) {
                 status[i] = S(Status::kKeyNotExist);
               } else if (it->second.read_locks == 0) {
                 status[i] = S(Status::kKeyNotReadable);
               } else {
                 status[i] = S(Status::kSuccess);
                 handle = it->second.handle;
               }
               StoreHandle(handles_out, i, handle);
             });
}

void L1Index::FinishRead(const KeyBatch& batch, uint64_t read_locks,
                         uint8_t* status) {
  ForEachKey(batch, /*advance_clock=*/false,
             [&](Shard& s, const KeyView& v, size_t i, uint64_t) {
               auto it = s.map.find(v);
               if (it == s.map.end() || !it->second.resident) {
                 status[i] = S(Status::kKeyNotExist);
                 return;
               }
               Entry& e = it->second;
               if (e.read_locks == 0) {
                 status[i] = S(Status::kKeyInWrongState);
                 return;
               }
               e.read_locks =
                   e.read_locks > read_locks ? e.read_locks - read_locks : 0;
               status[i] = S(Status::kSuccess);
             });
}

void L1Index::Touch(const KeyBatch& batch) {
  ForEachKey(batch, /*advance_clock=*/true,
             [&](Shard& s, const KeyView& v, size_t, uint64_t ts) {
               auto it = s.map.find(v);
               if (it != s.map.end() && it->second.resident) {
                 MarkUsed(s, &it->second, ts);
               }
             });
}

std::vector<uint64_t> L1Index::Evict(size_t max_count) {
  std::vector<uint64_t> out;
  if (max_count == 0) {
    return out;
  }
  // Lock order is shard index order; per-key paths hold one shard at a time,
  // so this cannot deadlock.
  std::array<std::unique_lock<std::mutex>, kNumShards> locks;
  for (size_t i = 0; i < kNumShards; ++i) {
    locks[i] = std::unique_lock<std::mutex>(shards_[i].mu);
  }

  auto first_evictable = [](Entry* e) {
    while (e != nullptr && e->read_locks != 0) {
      e = e->next;
    }
    return e;
  };
  // Min-heap of each shard's oldest evictable entry, keyed by timestamp.
  using Head = std::tuple<uint64_t, size_t, Entry*>;
  std::priority_queue<Head, std::vector<Head>, std::greater<Head>> heap;
  for (size_t i = 0; i < kNumShards; ++i) {
    if (Entry* e = first_evictable(shards_[i].lru_head)) {
      heap.emplace(e->lru_ts, i, e);
    }
  }
  while (out.size() < max_count && !heap.empty()) {
    auto [ts, shard_idx, e] = heap.top();
    heap.pop();
    Shard& s = shards_[shard_idx];
    Entry* next = first_evictable(e->next);
    out.push_back(e->handle);
    LruUnlink(s, e);
    s.map.erase(s.map.find(*e->key));
    s.resident.fetch_sub(1, std::memory_order_relaxed);
    if (next != nullptr) {
      heap.emplace(next->lru_ts, shard_idx, next);
    }
  }
  return out;
}

size_t L1Index::ResidentCount() const {
  int64_t total = 0;
  for (const Shard& s : shards_) {
    total += s.resident.load(std::memory_order_relaxed);
  }
  return static_cast<size_t>(total);
}

size_t L1Index::StagedCount() const {
  int64_t total = 0;
  for (const Shard& s : shards_) {
    total += s.staged.load(std::memory_order_relaxed);
  }
  return static_cast<size_t>(total);
}

}  // namespace lmcache::l1_index
