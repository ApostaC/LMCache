// SPDX-License-Identifier: Apache-2.0
//
// Python binding of lmcache::l1_index::L1Index as lmcache_l1_index_cpp.L1Index.
// Contract: prototype/native_l1_index/interface.py.

#include <pybind11/pybind11.h>

#include <cstdint>
#include <string>
#include <string_view>

#include "l1_index.h"

namespace py = pybind11;

using lmcache::l1_index::KeyBatch;
using lmcache::l1_index::L1Index;

namespace {

// Read-only view of any C-contiguous buffer (bytes, bytearray, memoryview,
// numpy). PyBUF_SIMPLE rejects non-contiguous buffers with BufferError.
// py::buffer::request() is not used because it asks for strides and format,
// which would accept a strided memoryview without complaint.
class ByteView {
 public:
  explicit ByteView(const py::handle& obj) {
    if (PyObject_GetBuffer(obj.ptr(), &view_, PyBUF_SIMPLE) != 0) {
      throw py::error_already_set();
    }
  }
  ~ByteView() { PyBuffer_Release(&view_); }
  ByteView(const ByteView&) = delete;
  ByteView& operator=(const ByteView&) = delete;

  const uint8_t* data() const { return static_cast<const uint8_t*>(view_.buf); }
  size_t size() const { return static_cast<size_t>(view_.len); }

 private:
  Py_buffer view_{};
};

// Uninitialized bytes object of `n` bytes that is filled with the GIL
// released. Safe because the object is not visible to any other thread until
// it is returned.
py::bytes NewBytes(size_t n) {
  PyObject* obj =
      PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(n));
  if (obj == nullptr) {
    throw py::error_already_set();
  }
  return py::reinterpret_steal<py::bytes>(obj);
}

uint8_t* MutableData(py::bytes& b) {
  return reinterpret_cast<uint8_t*>(PyBytes_AS_STRING(b.ptr()));
}

// Python ints are bounded by the C++ signature (int64_t); this checks the
// contract's value rules on top.
KeyBatch MakeBatch(const L1Index& index, int64_t prefix_id, int64_t kv_rank,
                   const ByteView& hashes) {
  if (prefix_id < 0 || !index.IsKnownPrefix(static_cast<uint64_t>(prefix_id))) {
    throw py::value_error("unknown prefix_id " + std::to_string(prefix_id));
  }
  if (hashes.size() % index.hash_len() != 0) {
    throw py::value_error(
        "chunk_hashes length " + std::to_string(hashes.size()) +
        " is not a multiple of hash_len " + std::to_string(index.hash_len()));
  }
  return KeyBatch{static_cast<uint64_t>(prefix_id), kv_rank, hashes.data(),
                  hashes.size() / index.hash_len()};
}

void CheckReadLocks(int64_t read_locks) {
  if (read_locks < 1) {
    throw py::value_error("read_locks must be >= 1");
  }
}

}  // namespace

PYBIND11_MODULE(lmcache_l1_index_cpp, m) {
  m.doc() = "C++ prototype of the LMCache L1 object index";

  py::class_<L1Index>(m, "L1Index")
      .def(py::init([](int64_t hash_len) {
             if (hash_len < 1) {
               throw py::value_error("hash_len must be >= 1");
             }
             return new L1Index(hash_len);
           }),
           py::arg("hash_len"))
      .def(
          "intern_prefix",
          [](L1Index& self, const py::bytes& prefix) {
            const std::string_view sv(PyBytes_AS_STRING(prefix.ptr()),
                                      PyBytes_GET_SIZE(prefix.ptr()));
            py::gil_scoped_release release;
            return self.InternPrefix(sv);
          },
          py::arg("prefix"))
      .def(
          "reserve_write",
          [](L1Index& self, int64_t prefix_id, int64_t kv_rank,
             const py::object& chunk_hashes, const py::object& handles) {
            ByteView hashes(chunk_hashes);
            ByteView handle_buf(handles);
            const KeyBatch batch = MakeBatch(self, prefix_id, kv_rank, hashes);
            if (handle_buf.size() != batch.n * sizeof(uint64_t)) {
              throw py::value_error(
                  "handles must hold exactly one uint64 per key");
            }
            py::bytes status = NewBytes(batch.n);
            uint8_t* status_ptr = MutableData(status);
            {
              py::gil_scoped_release release;
              self.ReserveWrite(batch, handle_buf.data(), status_ptr);
            }
            return status;
          },
          py::arg("prefix_id"), py::arg("kv_rank"), py::arg("chunk_hashes"),
          py::arg("handles"))
      .def(
          "finish_write",
          [](L1Index& self, int64_t prefix_id, int64_t kv_rank,
             const py::object& chunk_hashes) {
            ByteView hashes(chunk_hashes);
            const KeyBatch batch = MakeBatch(self, prefix_id, kv_rank, hashes);
            py::bytes status = NewBytes(batch.n);
            uint8_t* status_ptr = MutableData(status);
            {
              py::gil_scoped_release release;
              self.FinishWrite(batch, status_ptr);
            }
            return status;
          },
          py::arg("prefix_id"), py::arg("kv_rank"), py::arg("chunk_hashes"))
      .def(
          "reserve_read",
          [](L1Index& self, int64_t prefix_id, int64_t kv_rank,
             const py::object& chunk_hashes, int64_t read_locks) {
            ByteView hashes(chunk_hashes);
            const KeyBatch batch = MakeBatch(self, prefix_id, kv_rank, hashes);
            CheckReadLocks(read_locks);
            py::bytes status = NewBytes(batch.n);
            py::bytes handles = NewBytes(batch.n * sizeof(uint64_t));
            uint8_t* status_ptr = MutableData(status);
            uint8_t* handles_ptr = MutableData(handles);
            {
              py::gil_scoped_release release;
              self.ReserveRead(batch, static_cast<uint64_t>(read_locks),
                               status_ptr, handles_ptr);
            }
            return py::make_tuple(status, handles);
          },
          py::arg("prefix_id"), py::arg("kv_rank"), py::arg("chunk_hashes"),
          py::arg("read_locks") = 1)
      .def(
          "unsafe_read",
          [](L1Index& self, int64_t prefix_id, int64_t kv_rank,
             const py::object& chunk_hashes) {
            ByteView hashes(chunk_hashes);
            const KeyBatch batch = MakeBatch(self, prefix_id, kv_rank, hashes);
            py::bytes status = NewBytes(batch.n);
            py::bytes handles = NewBytes(batch.n * sizeof(uint64_t));
            uint8_t* status_ptr = MutableData(status);
            uint8_t* handles_ptr = MutableData(handles);
            {
              py::gil_scoped_release release;
              self.UnsafeRead(batch, status_ptr, handles_ptr);
            }
            return py::make_tuple(status, handles);
          },
          py::arg("prefix_id"), py::arg("kv_rank"), py::arg("chunk_hashes"))
      .def(
          "finish_read",
          [](L1Index& self, int64_t prefix_id, int64_t kv_rank,
             const py::object& chunk_hashes, int64_t read_locks) {
            ByteView hashes(chunk_hashes);
            const KeyBatch batch = MakeBatch(self, prefix_id, kv_rank, hashes);
            CheckReadLocks(read_locks);
            py::bytes status = NewBytes(batch.n);
            uint8_t* status_ptr = MutableData(status);
            {
              py::gil_scoped_release release;
              self.FinishRead(batch, static_cast<uint64_t>(read_locks),
                              status_ptr);
            }
            return status;
          },
          py::arg("prefix_id"), py::arg("kv_rank"), py::arg("chunk_hashes"),
          py::arg("read_locks") = 1)
      .def(
          "touch",
          [](L1Index& self, int64_t prefix_id, int64_t kv_rank,
             const py::object& chunk_hashes) {
            ByteView hashes(chunk_hashes);
            const KeyBatch batch = MakeBatch(self, prefix_id, kv_rank, hashes);
            py::gil_scoped_release release;
            self.Touch(batch);
          },
          py::arg("prefix_id"), py::arg("kv_rank"), py::arg("chunk_hashes"))
      .def(
          "evict",
          [](L1Index& self, int64_t max_count) {
            if (max_count < 0) {
              throw py::value_error("max_count must be >= 0");
            }
            std::vector<uint64_t> evicted;
            {
              py::gil_scoped_release release;
              evicted = self.Evict(static_cast<size_t>(max_count));
            }
            return py::bytes(reinterpret_cast<const char*>(evicted.data()),
                             evicted.size() * sizeof(uint64_t));
          },
          py::arg("max_count"))
      .def("resident_count",
           [](const L1Index& self) {
             py::gil_scoped_release release;
             return self.ResidentCount();
           })
      .def("staged_count", [](const L1Index& self) {
        py::gil_scoped_release release;
        return self.StagedCount();
      });
}
