// SPDX-License-Identifier: Apache-2.0
//
// C ABI shim over lmcache::lmcache_native::TTLLock (csrc/lmcache_native/
// ttl_lock.{h,cpp}, unmodified) so Rust can call it. Rust only sees an opaque
// pointer; construction and destruction stay on the C++ side.
//
// Every function is noexcept: a C++ exception unwinding into Rust is
// undefined behavior. TTLLock's methods do not throw; `new` can throw
// std::bad_alloc, which is turned into a null return here.

#include <cstdint>
#include <new>

#include "ttl_lock.h"

using lmcache::lmcache_native::TTLLock;

extern "C" {

struct lmc_ttl_lock;  // opaque to Rust; really a TTLLock

lmc_ttl_lock* lmc_ttl_lock_new(uint32_t ttl_second) noexcept {
  return reinterpret_cast<lmc_ttl_lock*>(new (std::nothrow)
                                             TTLLock(ttl_second));
}

void lmc_ttl_lock_free(lmc_ttl_lock* lock) noexcept {
  delete reinterpret_cast<TTLLock*>(lock);
}

void lmc_ttl_lock_lock(lmc_ttl_lock* lock) noexcept {
  reinterpret_cast<TTLLock*>(lock)->lock();
}

void lmc_ttl_lock_unlock(lmc_ttl_lock* lock) noexcept {
  reinterpret_cast<TTLLock*>(lock)->unlock();
}

bool lmc_ttl_lock_is_locked(const lmc_ttl_lock* lock) noexcept {
  return reinterpret_cast<const TTLLock*>(lock)->is_locked();
}

void lmc_ttl_lock_reset(lmc_ttl_lock* lock) noexcept {
  reinterpret_cast<TTLLock*>(lock)->reset();
}

}  // extern "C"
