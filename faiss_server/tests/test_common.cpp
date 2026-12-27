#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include <boost/filesystem.hpp>
#include <boost/make_shared.hpp>
#include <boost/smart_ptr/atomic_shared_ptr.hpp>

#include "common/constants.h"
#include "common/path.h"
#include "common/timer.h"
#include "common/vector_utils.h"

struct FakeSnapshot {
  uint64_t version;
  std::vector<std::string> labels;
};

static void TestVectorUtils() {
  std::vector<float> vecs = {3.0f, 4.0f, 0.0f, 0.0f, 1.0f, 2.0f, 2.0f, 0.0f};
  NormalizeL2(vecs.data(), 2, 4);
  assert(std::fabs(vecs[0] - 0.6f) < 1e-6f);
  assert(std::fabs(vecs[1] - 0.8f) < 1e-6f);
  assert(std::fabs(vecs[2]) < 1e-6f);
  assert(std::fabs(vecs[3]) < 1e-6f);
  assert(std::fabs(vecs[4] - 1.0f / 3.0f) < 1e-6f);
  assert(std::fabs(vecs[5] - 2.0f / 3.0f) < 1e-6f);
  assert(std::fabs(vecs[6] - 2.0f / 3.0f) < 1e-6f);

  std::vector<float> zero = {0.0f, 0.0f, 0.0f};
  NormalizeL2(zero.data(), 1, 3);
  for (float v : zero) {
    assert(std::isfinite(v) && v == 0.0f);
  }

  NormalizeL2(nullptr, 5, 4);
  NormalizeL2(zero.data(), 0, 3);
  NormalizeL2(zero.data(), 1, 0);
  std::cout << "[PASS] TestVectorUtils\n";
}

static void TestConstants() {
  assert(ResolveFactoryDesc("DEFAULT", "") == "Flat");
  assert(ResolveFactoryDesc("IVF100", "") == "IVF100,Flat");
  assert(ResolveFactoryDesc("OPQ16_64_IMI2x8_PQ8_16", "") == "OPQ16_64,IMI2x8,PQ8+16");
  assert(ResolveFactoryDesc("HNSW32", "") == "HNSW32");
  assert(ResolveFactoryDesc("CUSTOM", "IVF256,SQ8") == "IVF256,SQ8");
  assert(ResolveFactoryDesc("IVF64,Flat", "") == "IVF64,Flat");
  std::cout << "[PASS] TestConstants\n";
}

static void TestTimer() {
  Timer timer;
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  assert(timer.UsCost() >= 1000);
  assert(timer.MsCost() >= 1);
  std::cout << "[PASS] TestTimer\n";
}

static void TestPathAndAtomicRename() {
  const uint64_t v = GenTimeVersion();
  assert(v >= 20200101000000ULL && v <= 29991231235959ULL);

  assert(IsSafeName("DSSM_V1"));
  assert(IsSafeName("IVF100"));
  assert(!IsSafeName(""));
  assert(!IsSafeName("."));
  assert(!IsSafeName(".."));
  assert(!IsSafeName("a/b"));
  assert(!IsSafeName("a\\b"));
  assert(GetIndexFileName("IVF100") == "IVF100.index");

  boost::system::error_code ec;
  boost::filesystem::path base = boost::filesystem::temp_directory_path(ec);
  if (ec) {
    base = boost::filesystem::path("/tmp");
    ec.clear();
  }
  base /= ("faiss_server_test_" + std::to_string(v));
  boost::filesystem::remove_all(base, ec);

  const std::string tmp_dir = GenTempVersionDir(base.string(), "DSSM_V1", v);
  const std::string final_dir = GenVersionDir(base.string(), "DSSM_V1", v);
  assert(MkdirIfNotExist(tmp_dir));
  assert(MkdirIfNotExist(tmp_dir));
  assert(AtomicRenameDir(tmp_dir, final_dir));
  ec.clear();
  assert(!boost::filesystem::exists(tmp_dir, ec));
  ec.clear();
  assert(boost::filesystem::is_directory(final_dir, ec));

  boost::filesystem::remove_all(base, ec);
  std::cout << "[PASS] TestPathAndAtomicRename\n";
}

static void TestAtomicSnapshotSwap() {
  boost::atomic_shared_ptr<const FakeSnapshot> slot;
  slot.store(boost::make_shared<FakeSnapshot>(FakeSnapshot{1, {"a", "b"}}));

  std::atomic_bool done{false};
  std::thread reader([&slot, &done]() {
    uint64_t last = 0;
    while (!done.load()) {
      auto snap = slot.load();
      assert(snap != nullptr);
      assert(snap->version >= last);
      assert(snap->labels.size() == 2);
      last = snap->version;
    }
  });

  for (uint64_t ver = 2; ver <= 200; ++ver) {
    slot.store(boost::make_shared<FakeSnapshot>(FakeSnapshot{ver, {"x_" + std::to_string(ver), "y"}}));
  }
  done.store(true);
  reader.join();
  auto final_snap = slot.load();
  assert(final_snap->version == 200);
  std::cout << "[PASS] TestAtomicSnapshotSwap\n";
}

int main() {
  TestVectorUtils();
  TestConstants();
  TestTimer();
  TestPathAndAtomicRename();
  TestAtomicSnapshotSwap();
  std::cout << "ALL TESTS PASSED\n";
  return 0;
}
