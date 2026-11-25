// SPDX-License-Identifier: Apache-2.0
//
// Native L1 object index: the per-key state table of an L1 cache (staged /
// resident, read-lock counts, LRU order). Python-free so the same code can be
// driven from a plain C++ stress harness under ThreadSanitizer.
//
// Locking: keys are spread over kNumShards shards by the top bits of their
// 64-bit hash. Every per-key operation holds exactly one shard mutex, so
// threads that touch different shards never contend. LRU order is a global
// logical clock: each batch call takes one range of timestamps from a single
// atomic counter, and each shard keeps its resident entries in an intrusive
// list sorted by timestamp. evict() locks all shards in index order and
// k-way merges the shard lists by timestamp, which yields the exact global
// LRU order when calls do not race.

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace lmcache::l1_index {

// Values match prototype/native_l1_index/interface.py::Status.
enum class Status : uint8_t {
  kSuccess = 0,
  kKeyNotExist = 1,
  kKeyNotReadable = 2,
  kKeyNotWritable = 3,
  kKeyInWrongState = 4,
};

// A batch of keys that share a prefix id and a KV rank. `hashes` points at
// n * hash_len bytes; key i is bytes [i * hash_len, (i + 1) * hash_len).
struct KeyBatch {
  uint64_t prefix_id;
  int64_t kv_rank;
  const uint8_t* hashes;
  size_t n;
};

class L1Index {
 public:
  // Throws std::invalid_argument if hash_len < 1.
  explicit L1Index(int64_t hash_len);

  L1Index(const L1Index&) = delete;
  L1Index& operator=(const L1Index&) = delete;

  size_t hash_len() const { return hash_len_; }

  // Returns the id of `prefix`, assigning the next dense id on first use.
  uint64_t InternPrefix(std::string_view prefix);

  // True if `prefix_id` was returned by InternPrefix.
  bool IsKnownPrefix(uint64_t prefix_id) const;

  // Batch methods. `status` (and `handles_out`) have room for batch.n
  // entries; `handles_in`/`handles_out` are n native-endian uint64 values at
  // any alignment. The caller has validated prefix id and sizes.
  void ReserveWrite(const KeyBatch& batch, const uint8_t* handles_in,
                    uint8_t* status);
  void FinishWrite(const KeyBatch& batch, uint8_t* status);
  void ReserveRead(const KeyBatch& batch, uint64_t read_locks, uint8_t* status,
                   uint8_t* handles_out);
  void UnsafeRead(const KeyBatch& batch, uint8_t* status, uint8_t* handles_out);
  void FinishRead(const KeyBatch& batch, uint64_t read_locks, uint8_t* status);
  void Touch(const KeyBatch& batch);

  // Removes up to max_count unlocked resident keys, least recently used
  // first, and returns their handles in that order.
  std::vector<uint64_t> Evict(size_t max_count);

  size_t ResidentCount() const;
  size_t StagedCount() const;

 private:
  static constexpr int kShardBits = 6;
  static constexpr size_t kNumShards = size_t{1} << kShardBits;

  struct Key {
    uint64_t hash;
    uint64_t prefix_id;
    int64_t kv_rank;
    std::string bytes;
  };

  // Borrowed form of Key used for lookups, so a lookup never copies the
  // chunk hash (needs C++20 heterogeneous lookup).
  struct KeyView {
    uint64_t hash;
    uint64_t prefix_id;
    int64_t kv_rank;
    std::string_view bytes;
  };

  struct KeyHash {
    using is_transparent = void;
    size_t operator()(const Key& k) const { return k.hash; }
    size_t operator()(const KeyView& k) const { return k.hash; }
  };

  struct KeyEq {
    using is_transparent = void;
    template <typename A, typename B>
    bool operator()(const A& a, const B& b) const {
      return a.hash == b.hash && a.prefix_id == b.prefix_id &&
             a.kv_rank == b.kv_rank &&
             std::string_view(a.bytes) == std::string_view(b.bytes);
    }
  };

  struct Entry {
    uint64_t handle = 0;
    uint64_t read_locks = 0;
    uint64_t lru_ts = 0;
    // Intrusive LRU links; only resident entries are linked. Map nodes are
    // never relocated, so raw pointers stay valid until the node is erased.
    Entry* prev = nullptr;
    Entry* next = nullptr;
    const Key* key = nullptr;
    bool resident = false;
  };

  using Map = std::unordered_map<Key, Entry, KeyHash, KeyEq>;

  struct alignas(64) Shard {
    std::mutex mu;
    Map map;
    Entry* lru_head = nullptr;  // least recently used
    Entry* lru_tail = nullptr;  // most recently used
    // Written under `mu`, read without it by the count methods.
    std::atomic<int64_t> resident{0};
    std::atomic<int64_t> staged{0};
  };

  KeyView MakeView(const KeyBatch& batch, size_t i) const;
  static size_t ShardIndex(uint64_t hash) { return hash >> (64 - kShardBits); }

  // Calls fn(shard, view, i, ts) for every key, holding that key's shard
  // mutex. Keys are visited shard by shard, in batch order within a shard.
  // `ts` is key i's LRU timestamp (0 unless advance_clock).
  template <typename Fn>
  void ForEachKey(const KeyBatch& batch, bool advance_clock, Fn&& fn);

  static void LruUnlink(Shard& s, Entry* e);
  // Inserts e by timestamp; normally at the tail.
  static void LruInsertSorted(Shard& s, Entry* e);
  static void MarkUsed(Shard& s, Entry* e, uint64_t ts);

  const size_t hash_len_;
  std::array<Shard, kNumShards> shards_;
  alignas(64) std::atomic<uint64_t> clock_{1};

  alignas(64) mutable std::mutex prefix_mu_;
  std::unordered_map<std::string, uint64_t> prefix_ids_;
  std::atomic<uint64_t> num_prefixes_{0};
};

}  // namespace lmcache::l1_index
