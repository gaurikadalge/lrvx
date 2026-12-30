/*
 * lrvx Engine
 * Developed by lrvx contributors (https://github.com/lrvx)
 *
 * Copyright (c) 2025 lrvx contributors
 * Licensed under the MIT License. See LICENSE file in the project root for full
 * license information.
 */

// The market-data hot path must not allocate in steady state. Nothing used to
// check that: the property held by discipline, and the pool's arena silently
// falls back to the heap once its inline buffer is exhausted, so a book deeper
// than the pool was sized for allocated mid-session with no signal.
//
// This binary replaces the global operator new with a counter, which is why it
// is a separate executable rather than a case in a shared test binary.

#include "lrvx/aggregator/custom/footprint_bar.h"
#include "lrvx/aggregator/custom/market_profile.h"
#include "lrvx/aggregator/custom/volume_profile.h"
#include "lrvx/book/events/book_update_event.h"
#include "lrvx/book/events/trade_event.h"
#include "lrvx/engine/abstract_market_data_subscriber.h"
#include "lrvx/util/eventing/event_bus.h"
#include "lrvx/util/memory/pool.h"

#include <gtest/gtest.h>
#include <atomic>
#include <cstdlib>
#include <limits>
#include <memory>
#include <memory_resource>
#include <new>
#include <string>
#include <utility>
#include <vector>

#if defined(_MSC_VER)
#include <malloc.h>  // _aligned_malloc / _aligned_free
#endif

// Replacing the global operator new is fundamentally incompatible with the
// sanitizers: they interpose new/delete themselves, so an allocation served
// by the sanitizer's operator new and released through this file's delete
// (which goes to free) is reported as alloc-dealloc-mismatch -- on gtest's
// own memory, before any lrvx code runs. Under a sanitizer build the counter
// is left alone and the cases skip; the guard still runs in every normal
// build, which is where it does its job.
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define LRVX_TEST_UNDER_SANITIZER 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || \
    __has_feature(memory_sanitizer)
#define LRVX_TEST_UNDER_SANITIZER 1
#endif
#endif

#ifndef LRVX_TEST_UNDER_SANITIZER
#define LRVX_TEST_UNDER_SANITIZER 0
#endif

#if LRVX_TEST_UNDER_SANITIZER
#define SKIP_UNDER_SANITIZER()                                         \
  GTEST_SKIP() << "allocation counting replaces global operator new, " \
                  "which the sanitizers interpose; covered by the "    \
                  "non-sanitizer builds"
#else
#define SKIP_UNDER_SANITIZER() ((void)0)
#endif

namespace
{

std::atomic<long> g_allocations{0};
std::atomic<bool> g_counting{false};

struct CountingScope
{
  CountingScope()
  {
    g_allocations.store(0, std::memory_order_relaxed);
    g_counting.store(true, std::memory_order_relaxed);
  }
  ~CountingScope() { g_counting.store(false, std::memory_order_relaxed); }
  long count() const { return g_allocations.load(std::memory_order_relaxed); }
};

void countAllocation()
{
  if (g_counting.load(std::memory_order_relaxed))
  {
    g_allocations.fetch_add(1, std::memory_order_relaxed);
  }
}

size_t countedCalloc(size_t count)
{
  countAllocation();
  return count;
}

}  // namespace

// The book takes its memory with std::calloc, which operator new does not see.
#define calloc(count, size) calloc(countedCalloc(count), size)
#include "lrvx/book/nlevel_order_book.h"
#undef calloc

namespace
{

using namespace lrvx;

// The bus slot holds the Handle until that slot is overwritten, so a pool
// smaller than the ring drains permanently and nothing circulates. Keep the
// ring small and the pool larger than it, which is the steady state a live
// deployment is in once the ring has wrapped.
constexpr size_t kRingCapacity = 64;
constexpr size_t kPoolCapacity = 255;
constexpr int kMaxDepth = 512;

struct DepthSink : public IMarketDataSubscriber
{
  SubscriberId id() const override { return 1; }
  void onBookUpdate(const BookUpdateEvent& ev) override { seen += ev.update.bids.size(); }
  size_t seen = 0;
};

using BookPool = pool::Pool<BookUpdateEvent, kPoolCapacity>;
using TestBus = EventBus<pool::Handle<BookUpdateEvent>, kRingCapacity>;

void publish(BookPool& pool, TestBus& bus, int events, int depth)
{
  for (int i = 0; i < events; ++i)
  {
    auto handle = pool.acquire();
    if (!handle)
    {
      continue;
    }
    auto& ev = **handle;
    ev.update.symbol = 1;
    ev.update.type = BookUpdateType::DELTA;
    for (int level = 0; level < depth; ++level)
    {
      ev.update.bids.emplace_back(Price::fromDouble(100.0 - level), Quantity::fromDouble(1.0));
      ev.update.asks.emplace_back(Price::fromDouble(100.0 + level), Quantity::fromDouble(1.0));
    }
    bus.publish(std::move(*handle));
  }
}

}  // namespace

#if !LRVX_TEST_UNDER_SANITIZER

void* operator new(size_t bytes)
{
  countAllocation();
  void* p = std::malloc(bytes);
  if (!p)
  {
    throw std::bad_alloc();
  }
  return p;
}

namespace
{

// MSVC's CRT has no std::aligned_alloc, and memory from _aligned_malloc must
// go back through _aligned_free rather than free().
void* alignedAlloc(size_t bytes, size_t align)
{
#if defined(_MSC_VER)
  return _aligned_malloc(bytes, align);
#else
  const size_t rounded = ((bytes + align - 1) / align) * align;
  return std::aligned_alloc(align, rounded);
#endif
}

void alignedFree(void* p) noexcept
{
#if defined(_MSC_VER)
  _aligned_free(p);
#else
  std::free(p);
#endif
}

}  // namespace

// pmr resources allocate through the aligned overload; counting only the
// plain one is how this guard silently measured nothing at first.
void* operator new(size_t bytes, std::align_val_t align)
{
  countAllocation();
  void* p = alignedAlloc(bytes, static_cast<size_t>(align));
  if (!p)
  {
    throw std::bad_alloc();
  }
  return p;
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { alignedFree(p); }
void operator delete(void* p, size_t, std::align_val_t) noexcept { alignedFree(p); }

#endif  // !LRVX_TEST_UNDER_SANITIZER

TEST(HotPathAllocation, SteadyStatePublishDoesNotAllocate)
{
  SKIP_UNDER_SANITIZER();
  auto pool = std::make_unique<BookPool>();
  TestBus bus;
  DepthSink sink;
  bus.subscribe(&sink);
  bus.start();

  publish(*pool, bus, 2000, 32);  // warm the arena and the vectors

  {
    CountingScope counting;
    publish(*pool, bus, 20000, 32);
    EXPECT_EQ(counting.count(), 0) << "market-data publish allocated in steady state";
  }

  // Guard the guard: if the pool drains, publish() skips every event and the
  // measurement above is of an empty loop rather than of the hot path. That
  // is exactly how this test read "zero allocations" while testing nothing.
  EXPECT_EQ(pool->exhaustionCount(), 0u) << "pool drained -- the test measured an idle loop";
  EXPECT_GT(pool->releaseCount(), 20000u) << "objects never circulated back to the pool";

  bus.stop();
}

// The regression that motivated this file: a book that deepens mid-session
// grows the pooled vectors, which the arena serves from the heap once its
// inline buffer runs out -- an allocation in the middle of trading.
TEST(HotPathAllocation, PrewarmAbsorbsALaterDepthIncrease)
{
  SKIP_UNDER_SANITIZER();
  auto pool = std::make_unique<BookPool>();
  TestBus bus;
  DepthSink sink;
  bus.subscribe(&sink);
  bus.start();

  pool->prewarm(
      [](BookUpdateEvent& ev)
      {
        ev.update.bids.reserve(kMaxDepth);
        ev.update.asks.reserve(kMaxDepth);
      });

  publish(*pool, bus, 500, 16);

  {
    CountingScope counting;
    publish(*pool, bus, 2000, kMaxDepth);
    EXPECT_EQ(counting.count(), 0) << "depth increase allocated despite prewarm";
  }

  bus.stop();
}

// Escaping to the heap must be observable rather than silent, so an
// undersized pool can be caught in the startup memory report.
TEST(HotPathAllocation, ArenaHeapFallbackIsCounted)
{
  // No global-new interposition here -- this reads the pool's own counter,
  // so it runs under the sanitizers too.
  auto pool = std::make_unique<BookPool>();
  const uint64_t before = pool->upstreamAllocations();

  pool->prewarm(
      [](BookUpdateEvent& ev)
      {
        ev.update.bids.reserve(8192);
        ev.update.asks.reserve(8192);
      });

  EXPECT_GT(pool->upstreamAllocations(), before)
      << "arena fell back to the heap without counting it";
  EXPECT_GT(pool->upstreamBytes(), 0u);
  EXPECT_GE(memory::CountingResource::totalAllocations(), pool->upstreamAllocations());
}

namespace
{

constexpr int kProfileLevels = 64;
constexpr int kProfilePeriods = 26;

// Every level in every expected period, from the middle of the range outwards.
template <typename Profile>
void trade(Profile& profile, int levels)
{
  for (int period = 0; period < kProfilePeriods; ++period)
  {
    for (int i = 0; i < levels; ++i)
    {
      const int offset = i % 2 == 0 ? i / 2 : -(i + 1) / 2;
      TradeEvent ev;
      ev.trade.price = Price::fromDouble(1000 + offset);
      ev.trade.quantity = Quantity::fromDouble(1 + i % 5);
      ev.trade.isBuy = i % 3 == 0;
      ev.trade.exchangeTsNs = UnixNanos::fromRaw(period * 1'800'000'000'000);
      profile.addTrade(ev);
    }
  }
}

// Everything that answers without a container of its own.
template <typename Profile>
int64_t readAll(const Profile& profile)
{
  int64_t sum = 0;
  if constexpr (requires { profile.poc(); })
  {
    sum += profile.poc().raw() + profile.valueAreaHigh().raw() + profile.valueAreaLow().raw();
  }
  if constexpr (requires { profile.currentPeriod(); })
  {
    sum += profile.initialBalanceHigh().raw() + profile.initialBalanceLow().raw() +
           profile.highPrice().raw() + profile.lowPrice().raw() +
           (profile.isPoorHigh() ? 1 : 0) + (profile.isPoorLow() ? 1 : 0);
  }
  for (int price = 900; price < 1100; ++price)
  {
    if constexpr (requires { profile.volumeAt(Price{}); })
    {
      sum += profile.volumeAt(Price::fromDouble(price)).raw();
    }
    else
    {
      sum += profile.levelAt(Price::fromDouble(price)) != nullptr ? 1 : 0;
    }
  }
  return sum;
}

template <typename Profile>
class ProfileAllocation : public ::testing::Test
{
};

using ProfileTypes = ::testing::Types<VolumeProfile<kProfileLevels>, FootprintBar<kProfileLevels>,
                                      MarketProfile<kProfileLevels, kProfilePeriods>>;
TYPED_TEST_SUITE(ProfileAllocation, ProfileTypes);

}  // namespace

TYPED_TEST(ProfileAllocation, NothingUpToTheExpectedLevels)
{
  SKIP_UNDER_SANITIZER();
  TypeParam profile;
  int64_t sum = 0;
  {
    CountingScope counting;
    trade(profile, kProfileLevels);
    sum = readAll(profile);
    EXPECT_EQ(counting.count(), 0);
  }
  EXPECT_NE(sum, 0);
  ASSERT_EQ(profile.numLevels(), static_cast<size_t>(kProfileLevels));

  // Guard the guard: growing past the expected levels has to be counted.
  {
    CountingScope counting;
    trade(profile, 10 * kProfileLevels);
    EXPECT_GT(counting.count(), 0);
  }
  ASSERT_EQ(profile.numLevels(), static_cast<size_t>(10 * kProfileLevels));

  {
    CountingScope counting;
    sum = readAll(profile);
    EXPECT_EQ(counting.count(), 0) << "reading a grown profile allocated";
  }
  EXPECT_NE(sum, 0);
}

TYPED_TEST(ProfileAllocation, TheMemoryStaysAfterClear)
{
  SKIP_UNDER_SANITIZER();
  TypeParam profile;
  trade(profile, 10 * kProfileLevels);
  {
    CountingScope counting;
    profile.clear();
    trade(profile, 10 * kProfileLevels);
    EXPECT_EQ(counting.count(), 0);
  }
  EXPECT_EQ(profile.numLevels(), static_cast<size_t>(10 * kProfileLevels));
}

TYPED_TEST(ProfileAllocation, NothingUpToTheExpectedLevelsInACopy)
{
  SKIP_UNDER_SANITIZER();
  TypeParam original;
  trade(original, 3);
  TypeParam copy = original;
  {
    CountingScope counting;
    trade(copy, kProfileLevels);
    EXPECT_EQ(counting.count(), 0);
  }
  EXPECT_EQ(copy.numLevels(), static_cast<size_t>(kProfileLevels));
}

namespace
{

constexpr int64_t kBookTickRaw = 1000000;  // 0.01

// Updates made before anything is counted, with prices in ticks.
class BookFeed
{
 public:
  BookUpdate& next(BookUpdateType type)
  {
    _events.push_back(std::make_unique<BookUpdateEvent>(std::pmr::get_default_resource()));
    _events.back()->update.type = type;
    return _events.back()->update;
  }

  void playTo(IOrderBook& book) const
  {
    for (const auto& ev : _events)
    {
      book.applyBookUpdate(*ev);
    }
  }

 private:
  std::vector<std::unique_ptr<BookUpdateEvent>> _events;
};

BookLevel at(int64_t tick, int64_t qtyRaw)
{
  return {Price::fromRaw(tick * kBookTickRaw), Quantity::fromRaw(qtyRaw)};
}

// `levels` of each side, `step` ticks apart, behind a touch at `bid` and one tick
// above it.
void snapshotOf(BookFeed& feed, int64_t bid, int64_t levels, int64_t step)
{
  BookUpdate& up = feed.next(BookUpdateType::SNAPSHOT);
  for (int64_t i = 0; i < levels; ++i)
  {
    up.bids.push_back(at(bid - i * step, 100));
    up.asks.push_back(at(bid + 1 + i * step, 100));
  }
}

constexpr int64_t kFarLevels = 6000;

// A few levels at the touch in a snapshot, and then deltas that add levels far
// behind it, most distant ones first.
void deepStretch(BookFeed& feed, int64_t bid, int64_t farLevels, int64_t step = 3)
{
  snapshotOf(feed, bid, 5, 1);
  for (int64_t i = farLevels; i > 0; i -= 10)
  {
    BookUpdate& up = feed.next(BookUpdateType::DELTA);
    for (int64_t k = 0; k < 10; ++k)
    {
      up.bids.push_back(at(bid - 1000 - (i - k) * step, 100));
      up.asks.push_back(at(bid + 1000 + (i - k) * step, 100));
    }
  }
}

}  // namespace

// 200 ticks of depth on each side, less than half of the window. The market goes
// a few windows up and down one tick at a time and is sent anew far away.
TEST(HotPathAllocation, ABookWhoseDepthFitsTheWindowNeverAllocates)
{
  SKIP_UNDER_SANITIZER();
  constexpr int64_t kDepth = 200;
  constexpr int64_t kWalk = 3 * 512;
  BookFeed feed;
  for (const int64_t start : {int64_t{100000}, int64_t{5000000}, int64_t{-100000}})
  {
    snapshotOf(feed, start, kDepth, 1);
    for (int64_t step = 1; step <= 2 * kWalk; ++step)
    {
      const bool rises = step <= kWalk;
      const int64_t bid = rises ? start + step : start + 2 * kWalk - step;
      BookUpdate& up = feed.next(BookUpdateType::DELTA);
      if (rises)
      {
        up.bids.push_back(at(bid - kDepth, 0));
        up.bids.push_back(at(bid, 100));
        up.asks.push_back(at(bid, 0));
        up.asks.push_back(at(bid + kDepth, 100));
      }
      else
      {
        up.bids.push_back(at(bid + 1, 0));
        up.bids.push_back(at(bid + 1 - kDepth, 100));
        up.asks.push_back(at(bid + 1 + kDepth, 0));
        up.asks.push_back(at(bid + 1, 100));
      }
    }
  }

  const auto book = std::make_unique<NLevelOrderBook<512>>(Price::fromRaw(kBookTickRaw));
  {
    CountingScope counting;
    feed.playTo(*book);
    EXPECT_EQ(counting.count(), 0) << "a book that fits its window allocated";
  }
  EXPECT_EQ(book->bestBid().value_or(Price{}).raw(), -100000 * kBookTickRaw);
  EXPECT_EQ(book->getBidLevels(1000).size(), size_t{kDepth});
  EXPECT_EQ(book->getAskLevels(1000).size(), size_t{kDepth});
}

// 512 levels in a row are all that the window can hold. However they come, and
// wherever they go in one update, they fit.
TEST(HotPathAllocation, ABookAsDeepAsItsWindowNeverAllocates)
{
  SKIP_UNDER_SANITIZER();
  constexpr int64_t kWidth = 512;
  constexpr int64_t kStart = 100000;
  const auto push = [](BookUpdate& up, int64_t bid, int64_t i, int64_t qty)
  {
    up.bids.push_back(at(bid - i, qty));
    up.asks.push_back(at(bid + 1 + i, qty));
  };
  for (const bool worstFirst : {false, true})
  {
    const auto nth = [&](int64_t i)
    { return worstFirst ? kWidth - 1 - i : i; };
    // The whole book moves by `jump` ticks in one delta.
    const auto move = [&](BookFeed& feed, int64_t from, int64_t jump, bool removalsFirst)
    {
      BookUpdate& up = feed.next(BookUpdateType::DELTA);
      for (const bool removal : {removalsFirst, !removalsFirst})
      {
        for (int64_t i = 0; i < kWidth; ++i)
        {
          push(up, removal ? from : from + jump, nth(i), removal ? 0 : 100);
        }
      }
    };
    for (const bool bySnapshot : {true, false})
    {
      BookFeed feed;
      if (bySnapshot)
      {
        BookUpdate& up = feed.next(BookUpdateType::SNAPSHOT);
        for (int64_t i = 0; i < kWidth; ++i)
        {
          push(up, kStart, nth(i), 100);
        }
      }
      else
      {
        for (int64_t i = 0; i < kWidth; ++i)
        {
          push(feed.next(BookUpdateType::DELTA), kStart, nth(i), 100);
        }
      }
      push(feed.next(BookUpdateType::DELTA), kStart, 0, 200);
      int64_t bid = kStart;
      for (const bool removalsFirst : {true, false})
      {
        for (const int64_t jump : {-600, 600, -5000, 5000})
        {
          move(feed, bid, jump, removalsFirst);
          bid += jump;
        }
      }

      SCOPED_TRACE(std::string(worstFirst ? "worst" : "best") + " level first, " +
                   (bySnapshot ? "in a snapshot" : "one in a delta"));
      const auto book = std::make_unique<NLevelOrderBook<512>>(Price::fromRaw(kBookTickRaw));
      {
        CountingScope counting;
        feed.playTo(*book);
        EXPECT_EQ(counting.count(), 0);
      }
      EXPECT_EQ(book->getBidLevels(1000).size(), size_t{kWidth});
      EXPECT_EQ(book->getAskLevels(1000).size(), size_t{kWidth});
    }
  }
}

// Two levels that are 511 ticks apart fit as well, also at the ends of the price range.
TEST(HotPathAllocation, TwoLevelsAWindowApartDoNotAllocate)
{
  SKIP_UNDER_SANITIZER();
  constexpr int64_t kGap = 511;
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
  const auto raw = [](int64_t priceRaw, int64_t qty)
  { return BookLevel{Price::fromRaw(priceRaw), Quantity::fromRaw(qty)}; };
  // The lower price of the bids and of the asks.
  for (const auto& [bid, ask] : {std::pair{int64_t{0}, int64_t{1000}}, {kMin, kMax - kGap}})
  {
    for (const int64_t gap : {kGap, kGap - 1, int64_t{400}})
    {
      for (const bool worstFirst : {false, true})
      {
        SCOPED_TRACE(::testing::Message() << "bids from " << bid << ", " << gap << " ticks apart, the "
                                          << (worstFirst ? "worst" : "best") << " first");
        const int64_t askBest = ask + kGap - gap;
        BookFeed feed;
        for (const bool worst : {worstFirst, !worstFirst})
        {
          BookUpdate& up = feed.next(BookUpdateType::DELTA);
          up.bids.push_back(raw(worst ? bid : bid + gap, 100));
          up.asks.push_back(raw(worst ? askBest + gap : askBest, 100));
        }
        const auto book = std::make_unique<NLevelOrderBook<512>>(Price::fromRaw(1));
        {
          CountingScope counting;
          feed.playTo(*book);
          EXPECT_EQ(counting.count(), 0);
        }
        EXPECT_EQ(book->bestBid(), Price::fromRaw(bid + gap));
        EXPECT_EQ(book->bestAsk(), Price::fromRaw(askBest));
        EXPECT_EQ(book->getBidLevels(10).size(), 2u);
        EXPECT_EQ(book->getAskLevels(10).size(), 2u);
      }
    }
  }
}

// What an update removes further on makes room for what it adds before that, however
// many far levels there are.
TEST(HotPathAllocation, AnUpdateThatReplacesFarLevelsDoesNotAllocate)
{
  SKIP_UNDER_SANITIZER();
  constexpr int64_t kStep = 1000;  // one level in a window
  for (int64_t levels = 1; levels <= 150; ++levels)
  {
    BookFeed first;
    snapshotOf(first, 0, levels + 1, kStep);
    BookFeed second;
    BookUpdate& up = second.next(BookUpdateType::DELTA);
    // One level comes and goes, the others move by a tick.
    up.bids.push_back(at(-600, 100));
    up.asks.push_back(at(600, 100));
    for (int64_t i = 1; i <= levels; ++i)
    {
      up.bids.push_back(at(-i * kStep - 1, 100));
      up.asks.push_back(at(i * kStep + 2, 100));
    }
    for (int64_t i = 1; i <= levels; ++i)
    {
      up.bids.push_back(at(-i * kStep, 0));
      up.asks.push_back(at(i * kStep + 1, 0));
    }
    up.bids.push_back(at(-600, 0));
    up.asks.push_back(at(600, 0));

    BookUpdate& shortLived = second.next(BookUpdateType::DELTA);
    for (const int64_t qty : {100, 0})
    {
      shortLived.bids.push_back(at(-600, qty));
      shortLived.asks.push_back(at(600, qty));
    }
    shortLived.bids.push_back(at(-601, 0));
    shortLived.asks.push_back(at(601, 0));

    const auto book = std::make_unique<NLevelOrderBook<512>>(Price::fromRaw(kBookTickRaw));
    first.playTo(*book);
    {
      CountingScope counting;
      second.playTo(*book);
      ASSERT_EQ(counting.count(), 0) << levels << " far levels";
    }
    ASSERT_EQ(book->getBidLevels(1000).size(), static_cast<size_t>(levels + 1));
    ASSERT_EQ(book->getAskLevels(1000).size(), static_cast<size_t>(levels + 1));
  }
}

// A snapshot deeper than the widest window takes a window and a table for each side
// before its levels are written, and the next one of its size finds them there.
TEST(HotPathAllocation, ADeepSnapshotTakesItsMemoryAtOnce)
{
  SKIP_UNDER_SANITIZER();
  constexpr int64_t kStep = 5;
  for (const auto& [levels, worstFirst] :
       {std::pair{8000, false}, {8000, true}, {20000, false}, {20000, true}})
  {
    SCOPED_TRACE(::testing::Message()
                 << levels << " levels, the " << (worstFirst ? "worst" : "best") << " first");
    BookFeed feed;
    BookUpdate& up = feed.next(BookUpdateType::SNAPSHOT);
    for (int64_t i = 0; i < levels; ++i)
    {
      const int64_t distance = (worstFirst ? levels - 1 - i : i) * kStep;
      up.bids.push_back(at(100000 - distance, 100));
      up.asks.push_back(at(100001 + distance, 100));
    }
    const auto book = std::make_unique<NLevelOrderBook<512>>(Price::fromRaw(kBookTickRaw));
    {
      CountingScope counting;
      feed.playTo(*book);
      EXPECT_GT(counting.count(), 0) << "the memory of the book is not counted";
      // For a side: the slots of the window, the far levels and their index.
      EXPECT_LE(counting.count(), 2 * 3);
    }
    {
      CountingScope counting;
      feed.playTo(*book);
      EXPECT_EQ(counting.count(), 0) << "the same snapshot allocated again";
    }
    EXPECT_EQ(book->getBidLevels(100000).size(), static_cast<size_t>(levels));
    EXPECT_EQ(book->getAskLevels(100000).size(), static_cast<size_t>(levels));
  }
}

// Far levels need memory of their own, once: the same stretch again, or fewer far
// levels at other prices, finds it there. At 3 ticks apart they fit the widest
// window, at 40 most of them do not.
TEST(HotPathAllocation, ABookKeepsTheMemoryOfItsFarLevels)
{
  SKIP_UNDER_SANITIZER();
  for (const int64_t step : {3, 40})
  {
    SCOPED_TRACE("ticks between the levels: " + std::to_string(step));
    BookFeed deep;
    deepStretch(deep, 100000, kFarLevels, step);
    BookFeed elsewhere;
    deepStretch(elsewhere, 900000, kFarLevels / 2, step);

    const auto book = std::make_unique<NLevelOrderBook<512>>(Price::fromRaw(kBookTickRaw));
    {
      CountingScope counting;
      deep.playTo(*book);
      EXPECT_GT(counting.count(), 0) << "the memory of the book is not counted";
    }
    ASSERT_EQ(book->getBidLevels(10000).size(), size_t{kFarLevels + 5});
    ASSERT_EQ(book->getAskLevels(10000).size(), size_t{kFarLevels + 5});

    {
      CountingScope counting;
      deep.playTo(*book);
      EXPECT_EQ(counting.count(), 0) << "the same stretch allocated again";
    }
    {
      CountingScope counting;
      elsewhere.playTo(*book);
      EXPECT_EQ(counting.count(), 0) << "fewer far levels than before allocated";
    }
    {
      CountingScope counting;
      book->clear();
      deep.playTo(*book);
      EXPECT_EQ(counting.count(), 0) << "clear() gave the memory away";
    }
    EXPECT_EQ(book->getBidLevels(10000).size(), size_t{kFarLevels + 5});
  }
}

// The touch comes and goes in a deep book, so that levels keep crossing the end of
// the window in both directions.
TEST(HotPathAllocation, AWindowThatMovesThroughADeepBookAllocatesOnce)
{
  SKIP_UNDER_SANITIZER();
  constexpr int64_t kDepth = 3000;
  BookFeed feed;
  snapshotOf(feed, 100000, kDepth, 1);
  for (const int64_t distance : {1, 100, 511, 512, 513, 5000})
  {
    for (const int64_t qty : {100, 0})
    {
      BookUpdate& up = feed.next(BookUpdateType::DELTA);
      up.bids.push_back(at(100000 + distance, qty));
      up.asks.push_back(at(100001 - distance, qty));
    }
  }
  // Down through the levels and up again.
  for (const int64_t qty : {0, 100})
  {
    for (int64_t i = 0; i < 2000; i += 20)
    {
      BookUpdate& up = feed.next(BookUpdateType::DELTA);
      for (int64_t k = i; k < i + 20; ++k)
      {
        const int64_t offset = qty == 0 ? k : 1999 - k;
        up.bids.push_back(at(100000 - offset, qty));
        up.asks.push_back(at(100001 + offset, qty));
      }
    }
  }

  const auto book = std::make_unique<NLevelOrderBook<512>>(Price::fromRaw(kBookTickRaw));
  feed.playTo(*book);
  {
    CountingScope counting;
    feed.playTo(*book);
    EXPECT_EQ(counting.count(), 0) << "the same stretch allocated again";
  }
  EXPECT_EQ(book->getBidLevels(10000).size(), size_t{kDepth});
  EXPECT_EQ(book->getAskLevels(10000).size(), size_t{kDepth});
}

// Best prices, the quantity at a price however far it is, and a fill from the levels
// near the touch.
TEST(HotPathAllocation, ReadingADeepBookDoesNotAllocate)
{
  SKIP_UNDER_SANITIZER();
  constexpr int64_t kStep = 40;
  BookFeed feed;
  deepStretch(feed, 100000, kFarLevels, kStep);
  const auto book = std::make_unique<NLevelOrderBook<512>>(Price::fromRaw(kBookTickRaw));
  feed.playTo(*book);

  int64_t sum = 0;
  {
    CountingScope counting;
    const Quantity near = Quantity::fromRaw(5 * 100);
    sum += book->consumeBids(near).first.raw() + book->consumeAsks(near).first.raw();
    for (const int64_t distance : {1000 + kStep, 1000 + kFarLevels * kStep})
    {
      sum += book->bidAtPrice(at(100000 - distance, 0).price).raw();
      sum += book->askAtPrice(at(100000 + distance, 0).price).raw();
    }
    sum += book->bestBid().has_value() + book->bestAsk().has_value() + book->mid().has_value();
    EXPECT_EQ(counting.count(), 0);
  }
  EXPECT_EQ(sum, 2 * 5 * 100 + 4 * 100 + 3);
}
