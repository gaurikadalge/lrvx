/*
 * lrvx Engine
 * Developed by lrvx contributors (https://github.com/lrvx)
 *
 * Copyright (c) 2025 lrvx contributors
 * Licensed under the MIT License. See LICENSE file in the project root for full
 * license information.
 *
 * WHEN TO USE: aggregate L2 market-data view (exchange depth feed in, best/top
 * levels out). It holds every level of the feed: those near the best price of a
 * side in an array indexed by tick that follows this price, the rest in a hash
 * table. No per-order state, no matching. For order-level books see
 * lrvx/book/l3/l3_order_book.h (market data) and lrvx/book/ladder_book.h (venue
 * matching).
 */

#pragma once

#include "lrvx/book/abstract_order_book.h"
#include "lrvx/book/events/book_update_event.h"
#include "lrvx/common.h"
#include "lrvx/util/base/math.h"
#include "lrvx/util/performance/force_inline.h"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace lrvx
{

namespace detail
{

// Memory that starts as zero bytes and is not written before it is used. A new
// page costs at the first write to it, so a large array that is taken in the
// middle of an update costs only for the pages that the update needs.
template <typename T>
struct ZeroedMemory
{
  using value_type = T;

  ZeroedMemory() = default;
  template <typename U>
  ZeroedMemory(const ZeroedMemory<U>&)
  {
  }

  T* allocate(size_t count)
  {
    void* memory = std::calloc(count, sizeof(T));
    if (memory == nullptr)
    {
      throw std::bad_alloc();
    }
    return static_cast<T*>(memory);
  }
  void deallocate(T* memory, size_t) { std::free(memory); }

  // A new element is left as it is when zero bytes are its default value.
  template <typename U>
  void construct(U* place)
  {
    constexpr auto kBytes = std::bit_cast<std::array<unsigned char, sizeof(U)>>(U{});
    if constexpr (kBytes != std::array<unsigned char, sizeof(U)>{})
    {
      std::construct_at(place);
    }
  }
  template <typename U, typename Arg>
  void construct(U* place, Arg&& arg)
  {
    std::construct_at(place, std::forward<Arg>(arg));
  }

  bool operator==(const ZeroedMemory&) const { return true; }
};

template <typename T>
using ZeroedVector = std::vector<T, ZeroedMemory<T>>;

// The levels of one side that are too far from its best price for the window of
// a BookLadder: packed in one array in no order, with a hash index of places in
// it. A walk over them passes nothing but levels.
class FarLevels
{
 public:
  struct Level
  {
    int64_t key;
    Quantity quantity;
  };

  bool empty() const { return _size == 0; }
  size_t size() const { return _size; }
  size_t capacity() const { return _levels.size(); }

  Quantity find(int64_t key) const
  {
    if (empty())
    {
      return {};
    }
    const uint32_t place = _index[slotOf(key)];
    return place != 0 ? _levels[place - 1].quantity : Quantity{};
  }

  // False when the level is new and there is no room for it.
  bool set(int64_t key, Quantity quantity) { return capacity() != 0 && write(key, quantity); }

  void remove(int64_t key)
  {
    if (!empty())
    {
      write(key, {});
    }
  }

  // Write the levels from `next` on whose keys are below `edge`, up to the first
  // that is not or that has no room here.
  template <typename Iterator, typename ToKey>
  Iterator write(Iterator next, Iterator end, int64_t edge, const ToKey& toKey)
  {
    if (capacity() == 0)
    {
      return next;
    }
    for (; next != end; ++next)
    {
      const int64_t key = toKey(next->price);
      const Quantity quantity = next->quantity;
      if (key >= edge)
      {
        break;
      }
      if (key < _lowest && !quantity.isZero() && _size < capacity())
      {
        // Below every level here, so it is new and needs no search, which would
        // mispredict at collisions. A sorted snapshot is written like this.
        const size_t slot = home(key);
        append(freeSlot(_index[slot] == 0 ? slot : after(slot)), key, quantity);
      }
      else if (!write(key, quantity))
      {
        break;
      }
    }
    return next;
  }

  void clear()
  {
    if (!empty())
    {
      std::ranges::fill(_index, 0u);
      _size = 0;
      _lowest = std::numeric_limits<int64_t>::max();
    }
  }

  // For a capacity that is a power of two and not less than the size.
  void reserve(size_t capacity)
  {
    ZeroedVector<Level> levels(capacity);
    ZeroedVector<uint32_t> index(capacity * 2);
    std::copy_n(_levels.begin(), _size, levels.begin());
    _levels = std::move(levels);
    _index = std::move(index);
    _shift = 64 - std::countr_zero(_index.size());
    for (size_t i = 0; i < _size; ++i)
    {
      _index[freeSlot(home(_levels[i].key))] = static_cast<uint32_t>(i + 1);
    }
  }

  int64_t bestKey() const
  {
    int64_t best = std::numeric_limits<int64_t>::min();
    for (size_t i = 0; i < _size; ++i)
    {
      best = std::max(best, _levels[i].key);
    }
    return best;
  }

  // Hand over the levels in `count` keys from `first` up, and forget them here.
  template <typename F>
  void take(int64_t first, size_t count, F&& f)
  {
    const auto takeAt = [&](size_t slot)
    {
      const Level level = _levels[_index[slot] - 1];
      erase(slot);
      f(level);
    };
    if (count < _size)
    {
      for (size_t i = 0; i < count; ++i)
      {
        const size_t slot = slotOf(first + static_cast<int64_t>(i));
        if (_index[slot] != 0)
        {
          takeAt(slot);
        }
      }
      return;
    }
    for (size_t i = 0; i < _size;)
    {
      const int64_t key = _levels[i].key;
      if (static_cast<uint64_t>(key) - static_cast<uint64_t>(first) < count)
      {
        // Another level comes to this place.
        takeAt(slotOf(key));
      }
      else
      {
        ++i;
      }
    }
  }

  std::vector<Level> bestFirst() const
  {
    std::vector<Level> levels(_levels.begin(), _levels.begin() + static_cast<ptrdiff_t>(_size));
    std::ranges::sort(levels, std::greater{}, &Level::key);
    return levels;
  }

 private:
  size_t home(int64_t key) const
  {
    return (static_cast<uint64_t>(key) * 0x9E3779B97F4A7C15ull) >> _shift;
  }
  size_t after(size_t slot) const { return (slot + 1) & (_index.size() - 1); }

  // The slot of a key, or the free slot where it would go.
  size_t slotOf(int64_t key) const
  {
    size_t slot = home(key);
    while (_index[slot] != 0 && _levels[_index[slot] - 1].key != key)
    {
      slot = after(slot);
    }
    return slot;
  }

  size_t freeSlot(size_t slot) const
  {
    while (_index[slot] != 0)
    {
      slot = after(slot);
    }
    return slot;
  }

  // False when the level is new and there is no room for it.
  LRVX_FORCE_INLINE bool write(int64_t key, Quantity quantity)
  {
    const size_t slot = slotOf(key);
    const uint32_t place = _index[slot];
    if (quantity.isZero())
    {
      if (place != 0)
      {
        erase(slot);
      }
      return true;
    }
    if (place != 0)
    {
      _levels[place - 1].quantity = quantity;
      return true;
    }
    if (_size == capacity())
    {
      return false;
    }
    append(slot, key, quantity);
    return true;
  }

  LRVX_FORCE_INLINE void append(size_t slot, int64_t key, Quantity quantity)
  {
    _levels[_size++] = {key, quantity};
    _index[slot] = static_cast<uint32_t>(_size);
    _lowest = std::min(_lowest, key);
  }

  // Remove the level of a slot. The last level takes its place.
  void erase(size_t slot)
  {
    const uint32_t place = _index[slot];
    closeGap(slot);
    const Level last = _levels[--_size];
    if (place != _size + 1)
    {
      _index[slotOf(last.key)] = place;
      _levels[place - 1] = last;
    }
  }

  // Free a slot so that no search stops short of what is behind it.
  void closeGap(size_t gap)
  {
    const size_t mask = _index.size() - 1;
    for (size_t slot = after(gap); _index[slot] != 0; slot = after(slot))
    {
      const size_t from = home(_levels[_index[slot] - 1].key);
      if (((slot - from) & mask) >= ((slot - gap) & mask))
      {
        _index[gap] = _index[slot];
        gap = slot;
      }
    }
    _index[gap] = 0;
  }

  // The first _size are levels.
  ZeroedVector<Level> _levels;
  // Places in _levels, counted from 1; 0 is a free slot. At most half are used.
  ZeroedVector<uint32_t> _index;
  size_t _size{0};
  int _shift{0};
  // No key is lower since the last clear.
  int64_t _lowest{std::numeric_limits<int64_t>::max()};
};

// One side of the book. A level has a key, its tick turned so that a higher key
// is a better price. The levels near the best one are in a ring of slots indexed
// by key, the window; the others are all worse than the window and in _far.
template <size_t MaxLevels>
class BookLadder
{
 public:
  BookLadder() = default;
  // Copies only: a ladder whose slots were moved away would not match its width.
  BookLadder(const BookLadder&) = default;
  BookLadder& operator=(const BookLadder&) = default;

  bool empty() const { return _best < _low; }
  int64_t best() const { return _best; }
  int64_t first() const { return _base; }
  int64_t last() const { return _base + static_cast<int64_t>(_width - 1); }

  Quantity at(int64_t key) const
  {
    if (inWindow(key))
    {
      return slots()[slotOf(key)];
    }
    return key < _base ? _far.find(key) : Quantity{};
  }

  // The number of levels is not above this.
  size_t sizeBound() const
  {
    return empty() ? 0 : static_cast<size_t>(_best - _low) + 1 + _far.size();
  }

  void clear()
  {
    if (empty())
    {
      return;
    }
    eachRun([](int64_t, Quantity* run, size_t size)
            { std::fill_n(run, size, Quantity{}); });
    forgetWindow();
    _far.clear();
  }

  // Write the levels of an update in their order; a snapshot replaces the side.
  template <typename Levels, typename ToKey>
  LRVX_FORCE_INLINE void write(const Levels& levels, bool snapshot, const ToKey& toKey)
  {
    if (snapshot)
    {
      clear();
    }
    if (levels.empty())
    {
      return;
    }
    if (snapshot)
    {
      // Venues sort their levels, so one of the ends is the best price.
      const int64_t front = toKey(levels.front().price);
      const int64_t back = toKey(levels.back().price);
      _base = startFor(std::max(front, back));
      if (std::min(front, back) < _base) [[unlikely]]
      {
        makeRoom(levels, toKey, front, back);
      }
    }
    writeLevels(levels.begin(), levels.end(), toKey);
  }

  // Best level first, until `f` returns false.
  template <typename F>
  void forEach(F&& f) const
  {
    if (empty())
    {
      return;
    }
    const Quantity* const slot = slots();
    const size_t mask = _width - 1;
    const int64_t low = _low;
    for (int64_t key = _best;; --key)
    {
      const Quantity quantity = slot[slotOf(key, mask)];
      if (!quantity.isZero() && !f(key, quantity))
      {
        return;
      }
      if (key == low)
      {
        break;
      }
    }
    if (!_far.empty())
    {
      for (const auto& [key, quantity] : _far.bestFirst())
      {
        if (!f(key, quantity))
        {
          return;
        }
      }
    }
  }

 private:
  static constexpr size_t kSlots = std::bit_ceil(MaxLevels);
  // The window grows up to this. It has most updates of the deepest feeds, and a
  // wider one takes longer to clear and leaves the nearer caches.
  static constexpr size_t kWideSlots = std::max<size_t>(kSlots, 32768);
  // So many far levels are cheaper to search for than a wider window. More of
  // them come from a deep feed, and the next table lasts for a long time.
  static constexpr size_t kFewFarLevels = std::max<size_t>(kSlots / 8, 16);
  static constexpr size_t kManyFarLevels = 8192;
  // An update of at most so many levels has the time to move the window.
  static constexpr ptrdiff_t kSmallUpdate = 64;
  static constexpr int64_t kMinKey = std::numeric_limits<int64_t>::min();
  static constexpr int64_t kMaxKey = std::numeric_limits<int64_t>::max();

  Quantity* slots() { return _width == kSlots ? _slots.data() : _wide.data(); }
  const Quantity* slots() const { return _width == kSlots ? _slots.data() : _wide.data(); }
  static size_t slotOf(int64_t key, size_t mask) { return static_cast<uint64_t>(key) & mask; }
  size_t slotOf(int64_t key) const { return slotOf(key, _width - 1); }

  // From one key up to another; more than any width when that is down.
  static uint64_t distance(int64_t from, int64_t to)
  {
    return static_cast<uint64_t>(to) - static_cast<uint64_t>(from);
  }
  bool inWindow(int64_t key) const { return distance(_base, key) < _width; }

  void forgetWindow()
  {
    _best = kMinKey;
    _low = kMaxKey;
  }

  // No window starts above this: its last key would not exist.
  int64_t highestStart() const { return kMaxKey - static_cast<int64_t>(_width - 1); }

  // The start of the window that has `best` at three quarters of it: room for
  // better prices above, and most of the window for the depth.
  int64_t startFor(int64_t best) const
  {
    const int64_t below = static_cast<int64_t>(_width - _width / 4 - 1);
    return std::min(std::max(best, kMinKey + below) - below, highestStart());
  }

  // The start of the lowest window that has `best`.
  int64_t lowestFor(int64_t best) const
  {
    const int64_t below = static_cast<int64_t>(_width - 1);
    return std::max(best, kMinKey + below) - below;
  }

  // The slots from _low to _best, in one or two runs without a gap in memory.
  template <typename F>
  void eachRun(F&& f)
  {
    const size_t count = static_cast<size_t>(_best - _low) + 1;
    const size_t size = std::min(count, _width - slotOf(_low));
    f(_low, slots() + slotOf(_low), size);
    if (size < count)
    {
      f(_low + static_cast<int64_t>(size), slots(), count - size);
    }
  }

  // Place the window for a snapshot with these ends, and take the memory for the
  // rest of its levels before they are written. A snapshot that is not sorted
  // makes the guess wrong, and its levels take what they need later.
  template <typename Levels, typename ToKey>
  LRVX_NO_INLINE void makeRoom(const Levels& levels, const ToKey& toKey, int64_t front, int64_t back)
  {
    const int64_t best = std::max(front, back);
    const int64_t worst = std::min(front, back);
    const uint64_t depth = distance(worst, best);
    const auto countFar = [&]() -> size_t
    {
      _base = startFor(best);
      if (depth < _width)
      {
        _base = std::min(_base, worst);
        return 0;
      }
      const auto edge = std::ranges::partition_point(
          levels, [&](const auto& level)
          { return (toKey(level.price) < _base) == (back > front); });
      return static_cast<size_t>(back > front ? edge - levels.begin() : levels.end() - edge);
    };
    size_t far = countFar();
    if (far > kFewFarLevels && _width < kWideSlots)
    {
      // Twice the depth, so that a shallow feed does not outgrow it.
      widen(std::bit_ceil(std::min<uint64_t>(depth, kWideSlots / 2) * 2));
      far = countFar();
    }
    if (far > _far.capacity())
    {
      _far.reserve(far <= kFewFarLevels
                       ? kFewFarLevels
                       : std::max(kManyFarLevels, std::bit_ceil(far + far / 8)));
    }
  }

  template <typename Iterator, typename ToKey>
  LRVX_FORCE_INLINE void writeLevels(Iterator next, Iterator end, const ToKey& toKey)
  {
    const bool isSmall = end - next <= kSmallUpdate;
    int64_t best = _best;
    int64_t low = _low;
    int64_t base = _base;
    size_t mask = _width - 1;
    Quantity* slot = slots();
    while (next != end)
    {
      const int64_t key = toKey(next->price);
      if (distance(base, key) <= mask) [[likely]]
      {
        const Quantity quantity = next->quantity;
        slot[slotOf(key, mask)] = quantity;
        // Masks and not branches: sets and removals come in no order to predict.
        const int64_t set = -static_cast<int64_t>(!quantity.isZero());
        best = std::max(best, (key & set) | (kMinKey & ~set));
        low = std::min(low, (key & set) | (kMaxKey & ~set));
        ++next;
        continue;
      }
      if (key < base)
      {
        const Iterator after = _far.write(next, end, base, toKey);
        if (after != next)
        {
          next = after;
          continue;
        }
      }
      _best = best;
      _low = low;
      writeOutside(next, end, toKey);
      ++next;
      best = _best;
      low = _low;
      base = _base;
      mask = _width - 1;
      slot = slots();
    }

    while (best > low && slot[slotOf(best, mask)].isZero())
    {
      --best;
    }
    _best = best;
    _low = low;
    const bool held = !slot[slotOf(best, mask)].isZero();
    // With far levels, the best one belongs in the third quarter of the window.
    if (!held || (!_far.empty() && distance(base, best) - _width / 2 >= _width / 4))
    {
      settle(held, isSmall);
    }
  }

  // Write the level at `next`, which is not in the window.
  template <typename Iterator, typename ToKey>
  LRVX_NO_INLINE void writeOutside(Iterator next, Iterator end, const ToKey& toKey)
  {
    const int64_t key = toKey(next->price);
    const Quantity quantity = next->quantity;
    if (quantity.isZero())
    {
      remove(key);
      return;
    }
    if (add(key, quantity))
    {
      return;
    }
    // What the rest of the update removes needs no room now.
    bool removed = false;
    while (++next != end)
    {
      if (next->quantity.isZero())
      {
        const int64_t laterKey = toKey(next->price);
        removed |= laterKey == key;
        remove(laterKey);
      }
    }
    while (!removed && !add(key, quantity))
    {
      grow();
    }
  }

  // Bring the bounds of the window to levels. False when it has none.
  bool tighten()
  {
    const Quantity* const slot = slots();
    while (_best > _low && slot[slotOf(_best)].isZero())
    {
      --_best;
    }
    while (_low < _best && slot[slotOf(_low)].isZero())
    {
      ++_low;
    }
    if (empty() || slot[slotOf(_best)].isZero())
    {
      forgetWindow();
      return false;
    }
    return true;
  }

  void put(int64_t key, Quantity quantity)
  {
    slots()[slotOf(key)] = quantity;
    _best = std::max(_best, key);
    _low = std::min(_low, key);
  }

  void remove(int64_t key)
  {
    if (inWindow(key))
    {
      slots()[slotOf(key)] = {};
    }
    else if (key < _base)
    {
      _far.remove(key);
    }
  }

  // A new level. False when it takes more memory.
  bool add(int64_t key, Quantity quantity)
  {
    if (key > last() && !raiseTo(key))
    {
      return false;
    }
    if (key >= _base)
    {
      put(key, quantity);
      return true;
    }
    if (_far.empty())
    {
      // Before a level is far, slide the window down as far as its best allows.
      const int64_t base = lowestFor(tighten() ? _best : key);
      if (base <= key)
      {
        _base = base;
        put(key, quantity);
        return true;
      }
    }
    return _far.set(key, quantity);
  }

  // Move the window up to a better price than it can hold; what falls out of it
  // goes to the far levels. False when they have no room for it.
  bool raiseTo(int64_t key)
  {
    int64_t base = std::max(_base, startFor(key));
    if (!tighten())
    {
      _base = base;
      return true;
    }
    // Leave as few levels behind as possible in one update: a little more than
    // this price needs, or none at all.
    const int64_t lowest = lowestFor(key);
    raise(std::min(base, std::max(_low, lowest + step())));
    return _base >= lowest;
  }

  // How far the window moves when it has a choice.
  int64_t step() const { return static_cast<int64_t>(std::min<size_t>(_width / 16, 128)); }

  // Raise the window to `base`, or as far as there is room for the levels that
  // it leaves behind.
  void raise(int64_t base)
  {
    for (; _low < base && _low <= _best; ++_low)
    {
      Quantity& level = slots()[slotOf(_low)];
      if (level.isZero())
      {
        continue;
      }
      if (!_far.set(_low, level))
      {
        base = _low;
        break;
      }
      level = {};
    }
    _base = base;
    if (empty())
    {
      forgetWindow();
    }
  }

  // Lower the window to `base` and bring back the levels it has reached.
  void lowerTo(int64_t base)
  {
    const size_t count = std::min<uint64_t>(distance(base, _base), _width);
    _base = base;
    _far.take(base, count, [this](const FarLevels::Level& level)
              { put(level.key, level.quantity); });
  }

  // The best level is not in the window, or not where it belongs. In the second
  // case move by a step, and in a small update: a price that runs comes with
  // large ones, which take long enough without it.
  LRVX_NO_INLINE void settle(bool held, bool isSmall)
  {
    if (!held)
    {
      forgetWindow();
      if (!_far.empty())
      {
        lowerTo(startFor(_far.bestKey()));
      }
      return;
    }
    const uint64_t height = distance(_base, _best);
    if (height >= _width / 2)
    {
      if (isSmall)
      {
        raise(std::min(_base, highestStart() - step()) + step());
      }
    }
    else if (isSmall || height < _width / 4)
    {
      lowerTo(std::max(_base, kMinKey + step()) - step());
    }
  }

  // More memory for far levels, after `add` had none.
  void grow()
  {
    if (_width < kWideSlots && _far.capacity() > 0)
    {
      widen(kWideSlots);
      lowerTo(std::min(_base, empty() ? highestStart() : startFor(_best)));
    }
    else
    {
      _far.reserve(_far.capacity() == 0 ? kFewFarLevels
                                        : std::max(kManyFarLevels, _far.capacity() * 2));
    }
  }

  void widen(size_t width)
  {
    ZeroedVector<Quantity> wide(width);
    if (!empty())
    {
      eachRun([&](int64_t key, const Quantity* run, size_t size)
              { std::copy_n(run, size, &wide[slotOf(key, width - 1)]); });
    }
    _wide = std::move(wide);
    _width = width;
  }

  // The levels of the window are from _low to _best. Neither needs to be one
  // itself while an update is written; afterwards _best is.
  int64_t _best{kMinKey};
  int64_t _low{kMaxKey};
  int64_t _base{0};
  size_t _width{kSlots};
  FarLevels _far;
  // The slots of a window wider than kSlots, which has them in _slots.
  ZeroedVector<Quantity> _wide;
  alignas(64) std::array<Quantity, kSlots> _slots{};
};

}  // namespace detail

// MaxLevels is the width in ticks of the part of a side that is stored in the
// object itself. A deeper side is held as well, with memory from the heap.
template <size_t MaxLevels = 8192>
class NLevelOrderBook : public IOrderBook
{
 public:
  static constexpr size_t MAX_LEVELS = MaxLevels;

  // The tick size arrives from instrument configuration and from every binding,
  // so a bad one is bad input rather than a programmer error and is rejected
  // here. A zero tick used to divide by zero while building the reciprocal and
  // leave a book that answered "one tick" for every price and a price of zero
  // for every index, for the rest of its life and without a single diagnostic.
  explicit NLevelOrderBook(Price tickSize)
      : _tickSize(tickSize)
  {
    if (_tickSize.raw() <= 0)
    {
      throw std::invalid_argument("NLevelOrderBook: tick size must be positive");
    }
    _tickSizeDiv = math::make_fastdiv64((uint64_t)_tickSize.raw());
  }

  std::optional<size_t> bestBidIndex() const { return slotOfBest(_bids); }
  std::optional<size_t> bestAskIndex() const { return slotOfBest(_asks); }

  void dump(std::ostream& os, size_t levels,
            int pricePrec = 4, int qtyPrec = 3, bool ansi = false) const
  {
    if (levels == 0)
    {
      return;
    }

    if (levels > 512)
    {
      levels = 512;
    }

    auto aBest = bestAsk();
    auto bBest = bestBid();

    const double ts = _tickSize.toDouble();
    os.setf(std::ios::fixed);
    os << "tick=" << std::setprecision(pricePrec) << ts
       << "  baseIndex=" << _bids.first() << "/" << ~_asks.last();

    if (aBest && bBest)
    {
      const double ba = aBest->toDouble(), bb = bBest->toDouble();
      os << "  spread=" << std::setprecision(pricePrec) << (ba - bb)
         << "  mid=" << std::setprecision(pricePrec) << ((ba + bb) * 0.5);
    }
    os << "\n";

    struct Row
    {
      double px{0}, qty{0};
      bool have{false};
    };

    std::array<Row, 512> asks{}, bids{};
    size_t na = 0, nb = 0;
    for (const PriceLevel& level : getAskLevels(levels))
    {
      asks[na++] = {level.price.toDouble(), level.quantity.toDouble(), true};
    }
    for (const PriceLevel& level : getBidLevels(levels))
    {
      bids[nb++] = {level.price.toDouble(), level.quantity.toDouble(), true};
    }

    auto num_len = [](double v, int prec) -> int
    {
      char buf[64];
      auto r = std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::fixed, prec);
      return int(r.ptr - buf);
    };

    auto print_num = [](std::ostream& o, double v, int prec, int width)
    {
      char buf[64];
      auto r = std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::fixed, prec);
      int len = int(r.ptr - buf);
      for (int i = 0; i < width - len; ++i)
      {
        o.put(' ');
      }
      o.write(buf, len);
    };

    auto print_dash = [](std::ostream& o, int width)
    {
      for (int i = 0; i < width - 1; ++i)
      {
        o.put(' ');
      }
      o.put('-');
    };

    int wQty = 7;
    int wPx = 6;

    for (size_t i = 0; i < na; ++i)
    {
      wQty = std::max(wQty, num_len(asks[i].qty, qtyPrec));
      wPx = std::max(wPx, num_len(asks[i].px, pricePrec));
    }

    for (size_t i = 0; i < nb; ++i)
    {
      wQty = std::max(wQty, num_len(bids[i].qty, qtyPrec));
      wPx = std::max(wPx, num_len(bids[i].px, pricePrec));
    }

    const char* RED = ansi ? "\033[31m" : "";
    const char* GRN = ansi ? "\033[32m" : "";
    const char* DIM = ansi ? "\033[2m" : "";
    const char* RST = ansi ? "\033[0m" : "";

    os << "  " << std::setw(wQty) << "ASK_QTY"
       << "  " << std::setw(wPx) << "ASK_PX"
       << "  " << DIM << "│" << RST << "  "
       << std::setw(wPx) << "BID_PX"
       << "  " << std::setw(wQty) << "BID_QTY"
       << "\n";

    const size_t rows = std::max(na, nb);

    for (size_t r = 0; r < rows; ++r)
    {
      os << "  ";
      if (r < na && asks[r].have)
      {
        os << RED;
        print_num(os, asks[r].qty, qtyPrec, wQty);
        os << RST;
      }
      else
      {
        print_dash(os, wQty);
      }

      os << "  ";
      if (r < na && asks[r].have)
      {
        os << RED;
        print_num(os, asks[r].px, pricePrec, wPx);
        os << RST;
      }
      else
      {
        print_dash(os, wPx);
      }

      os << "  " << DIM << "│" << RST << "  ";

      if (r < nb && bids[r].have)
      {
        os << GRN;
        print_num(os, bids[r].px, pricePrec, wPx);
        os << RST;
      }
      else
      {
        print_dash(os, wPx);
      }

      os << "  ";
      if (r < nb && bids[r].have)
      {
        os << GRN;
        print_num(os, bids[r].qty, qtyPrec, wQty);
        os << RST;
      }
      else
      {
        print_dash(os, wQty);
      }

      os << "\n";
    }
  }

  void applyBookUpdate(const BookUpdateEvent& ev) override
  {
    const auto& up = ev.update;

    // The touch, not the book (see BookUpdateType). Levels this book holds
    // behind the touch are still valid, so there is nothing a depth book
    // can safely do with one-level frames; it keeps tracking the depth feed.
    if (up.type == BookUpdateType::TOP_OF_BOOK)
    {
      return;
    }

    const math::FastDiv64 perTick = _tickSizeDiv;
    const bool snapshot = up.type == BookUpdateType::SNAPSHOT;
    _bids.write(up.bids, snapshot, [perTick](Price p)
                { return bidKey(p, perTick); });
    _asks.write(up.asks, snapshot, [perTick](Price p)
                { return askKey(p, perTick); });
  }

  std::optional<Price> bestBid() const override
  {
    if (_bids.empty()) [[unlikely]]
    {
      return std::nullopt;
    }
    return bidPrice(_bids.best(), _tickSize);
  }

  std::optional<Price> bestAsk() const override
  {
    if (_asks.empty()) [[unlikely]]
    {
      return std::nullopt;
    }
    return askPrice(_asks.best(), _tickSize);
  }

  Quantity bidAtPrice(Price p) const override { return _bids.at(bidKey(p, _tickSizeDiv)); }
  Quantity askAtPrice(Price p) const override { return _asks.at(askKey(p, _tickSizeDiv)); }

  std::pair<Quantity, Volume> consumeAsks(Quantity needQty) const
  {
    return consume(_asks, needQty, [tick = _tickSize](int64_t key)
                   { return askPrice(key, tick); });
  }

  std::pair<Quantity, Volume> consumeBids(Quantity needQty) const
  {
    return consume(_bids, needQty, [tick = _tickSize](int64_t key)
                   { return bidPrice(key, tick); });
  }

  Price tickSize() const { return _tickSize; }

  inline bool isCrossed() const
  {
    return !_bids.empty() && !_asks.empty() && _bids.best() >= ~_asks.best();
  }

  inline std::optional<Price> spread() const
  {
    if (_bids.empty() || _asks.empty())
    {
      return std::nullopt;
    }
    return askPrice(_asks.best(), _tickSize) - bidPrice(_bids.best(), _tickSize);
  }

  inline std::optional<Price> mid() const
  {
    if (_bids.empty() || _asks.empty())
    {
      return std::nullopt;
    }
    // Half of the sum, rounded towards zero, without the sum: it may not fit.
    const int64_t bid = bidPrice(_bids.best(), _tickSize).raw();
    const int64_t ask = askPrice(_asks.best(), _tickSize).raw();
    const int64_t half = (bid & ask) + ((bid ^ ask) >> 1);
    return Price::fromRaw(half + ((bid ^ ask) & static_cast<int64_t>(half < 0)));
  }

  struct PriceLevel
  {
    Price price;
    Quantity quantity;
  };

  std::vector<PriceLevel> getBidLevels(size_t maxLevels) const
  {
    return levelsOf(_bids, maxLevels, [tick = _tickSize](int64_t key)
                    { return bidPrice(key, tick); });
  }

  std::vector<PriceLevel> getAskLevels(size_t maxLevels) const
  {
    return levelsOf(_asks, maxLevels, [tick = _tickSize](int64_t key)
                    { return askPrice(key, tick); });
  }

  void clear()
  {
    _bids.clear();
    _asks.clear();
  }

 private:
  using Ladder = detail::BookLadder<MaxLevels>;

  // The key of a bid is its tick, that of an ask is ~tick: it falls as the tick
  // rises and, unlike -tick, exists for every tick.
  //
  // An off-tick quote is snapped away from the mid: the stored tick is never better
  // than the quote, so the book does not show a price that nobody offers. A price
  // is looked up at the tick where it would be stored.
  static int64_t bidKey(Price p, const math::FastDiv64& perTick)
  {
    return math::sdiv_floor(p.raw(), perTick);
  }
  static int64_t askKey(Price p, const math::FastDiv64& perTick)
  {
    return ~math::sdiv_ceil(p.raw(), perTick);
  }
  static Price bidPrice(int64_t key, Price tick) { return Price::fromRaw(tick.raw() * key); }
  static Price askPrice(int64_t key, Price tick) { return Price::fromRaw(tick.raw() * ~key); }

  static std::optional<size_t> slotOfBest(const Ladder& side)
  {
    if (side.empty())
    {
      return std::nullopt;
    }
    return static_cast<uint64_t>(side.best()) % MAX_LEVELS;
  }

  template <typename ToPrice>
  static std::vector<PriceLevel> levelsOf(const Ladder& side, size_t maxLevels, ToPrice toPrice)
  {
    std::vector<PriceLevel> levels(std::min(maxLevels, side.sizeBound()));
    if (!levels.empty())
    {
      PriceLevel* next = levels.data();
      PriceLevel* const end = next + levels.size();
      side.forEach(
          [&](int64_t key, Quantity quantity)
          {
            *next++ = {toPrice(key), quantity};
            return next != end;
          });
      levels.resize(static_cast<size_t>(next - levels.data()));
    }
    return levels;
  }

  template <typename ToPrice>
  static std::pair<Quantity, Volume> consume(const Ladder& side, Quantity needQty, ToPrice toPrice)
  {
    if (needQty.raw() <= 0)
    {
      return {Quantity{}, Volume{}};
    }

#if LRVX_HAS_NATIVE_INT128
    // Fast path: 128-bit accumulator with single division at end (GCC/Clang)
    int64_t remRaw = needQty.raw();
    __int128_t notionalRaw2 = 0;
    side.forEach(
        [&](int64_t key, Quantity quantity)
        {
          const int64_t takeRaw = std::min(quantity.raw(), remRaw);
          notionalRaw2 += static_cast<__int128_t>(takeRaw) *
                          static_cast<__int128_t>(toPrice(key).raw());
          remRaw -= takeRaw;
          return remRaw > 0;
        });

    // Narrowed with a check: the notional of a deep side can be past the range of
    // int64, and a wrapped one has the wrong sign.
    return {Quantity::fromRaw(needQty.raw() - remRaw),
            Volume::fromRaw(checkedNarrowI64(notionalRaw2 / Volume::Scale))};
#else
    // Fallback: use type-safe operators (slower but portable)
    Quantity remaining = needQty;
    Volume notional{};
    side.forEach(
        [&](int64_t key, Quantity available)
        {
          const Quantity take = available.raw() < remaining.raw() ? available : remaining;
          notional = notional + (take * toPrice(key));
          remaining = remaining - take;
          return remaining.raw() > 0;
        });

    return {needQty - remaining, notional};
#endif
  }

  Price _tickSize;
  math::FastDiv64 _tickSizeDiv;
  Ladder _bids;
  Ladder _asks;
};

}  // namespace lrvx
