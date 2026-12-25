#include "server-lab.h"
#include <cassert>
#include <vector>

int main() {
    assert(!server_lab::priority());
    server_lab::turns policy;
    // Negative is incompatible, zero is generating, 1 is background, 2+ are new shorts.
    auto fill = [&](std::vector<int> ids) {
        policy.order(ids, [](int i) { return i >= 0; }, [](int i) { return i > 0; }, [](int i) { return i >= 2; });
        return ids;
    };
    assert(fill({0, 1, -1, 2}) == std::vector<int>({0, 1, -1, 2}));
    assert(fill({0, 1, 2, 3}) == std::vector<int>({0, 2, 1, 3}));
    // Request 2 cancelled. No stale promotion and no second bypass.
    assert(fill({0, 1, 3, 4}) == std::vector<int>({0, 1, 3, 4}));
    for (int i = 10; i < 110; ++i) {
        auto order = fill({0, 1, i, i+1});
        assert(order.front() == 0 && order[1] == (i%2 ? 1 : i) && order.back() == i+1);
    }
    assert(fill({1}) == std::vector<int>({1}));
    assert(fill({2, 3, 1}) == std::vector<int>({2, 3, 1}));
    assert(fill({}) == std::vector<int>());
}
