#include "server-lab.h"
#include <cassert>
#include <vector>

static void test_l2_turns() {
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
        auto order = fill({0, 1, i, i + 1});
        assert(order.front() == 0 && order[1] == (i % 2 ? 1 : i) && order.back() == i + 1);
    }
    assert(fill({1}) == std::vector<int>({1}));
    assert(fill({2, 3, 1}) == std::vector<int>({2, 3, 1}));
    assert(fill({}) == std::vector<int>());
}

static void test_l34_bounded_continuation_and_controller() {
    struct slot_stub {
        int id;
        bool eligible;
        int done;
        int total;
    };

    // Reproduce L2 P64: slot 2 (64/96 continuing) must beat fresh slot 3 (0/64),
    // and next turn must give oldest background slot 1 its guaranteed turn.
    server_lab::turns policy;
    auto run_turn = [&](std::vector<slot_stub> & s) {
        return policy.order_bounded(
            s,
            [](const slot_stub & x) { return x.eligible; },
            [](const slot_stub & x) { return x.done < x.total; },
            [](const slot_stub & x) { return x.done > 0 && x.done < x.total && x.total <= 128; },
            [](const slot_stub & x) { return x.done == 0 && x.total <= 128; });
    };

    std::vector<slot_stub> s1 = { {0, true, 64, 64}, {1, true, 256, 2048}, {2, true, 64, 96}, {3, true, 0, 64} };
    assert(run_turn(s1));
    assert(s1[1].id == 2 && policy.owed);

    std::vector<slot_stub> s2 = { {0, true, 64, 64}, {1, true, 256, 2048}, {2, true, 64, 96}, {3, true, 0, 64} };
    assert(!run_turn(s2));
    assert(s2[1].id == 1 && !policy.owed);

    // NemoChonk TP4 hardware profile: n_embd=3072, f32_oneshot=true -> pmr=107 -> prunes 64.
    server_lab::hardware_profile nemo;
    nemo.n_embd         = 3072;
    nemo.tp_width       = 4;
    nemo.peer_min_elems = 327680;
    nemo.f32_oneshot    = true;
    nemo.hybrid_or_rec  = true;
    assert(nemo.peer_min_rows() == 107);
    assert(nemo.in_f32_oneshot_dead_zone(64));
    assert(!nemo.in_f32_oneshot_dead_zone(128));
    assert(nemo.build_ladder() == std::vector<int32_t>({32, 128, 192, 256, 384, 512}));

    server_lab::step_controller ctrl;
    ctrl.init(nemo, 450.0);
    assert(ctrl.current_rung() == 128);
    assert(ctrl.prompt_budget(1, true) == 129);
    assert(ctrl.prompt_budget(0, false) == 128);

    auto make_step = [&](int32_t n_prompt, int32_t pos, bool isolated) {
        server_lab::step_controller::pending_step st;
        st.active          = true;
        st.rung_idx        = ctrl.rung_idx;
        st.target_rung     = ctrl.current_rung();
        st.expected_prompt = ctrl.current_rung();
        st.n_decode        = 1;
        st.n_prompt        = n_prompt;
        st.prompt_pos      = pos;
        st.isolated        = isolated;
        return st;
    };

    // Async step must not update EWMA and must filter immediate drain step.
    assert(!ctrl.observe_step(make_step(128, 0, false), false, 2.0));
    assert(ctrl.had_unsynced_prev && ctrl.rung_ms[ctrl.rung_idx] == 0.0);
    assert(!ctrl.observe_step(make_step(128, 128, false), true, 900.0));
    assert(!ctrl.had_unsynced_prev && ctrl.current_rung() == 128);

    // Sub-linear Nemo ramp: 128 (290ms) -> 192 (350ms) -> 256 (415ms, locks in sweet spot).
    for (int i = 0; i < 3; ++i) assert(ctrl.observe_step(make_step(128, i * 128, false), true, 290.0));
    assert(ctrl.current_rung() == 192);
    for (int i = 0; i < 3; ++i) assert(ctrl.observe_step(make_step(192, 512 + i * 192, false), true, 350.0));
    assert(ctrl.current_rung() == 256);
    for (int i = 0; i < 8; ++i) {
        assert(ctrl.observe_step(make_step(256, 2048 + i * 256, false), true, 415.0));
        assert(ctrl.current_rung() == 256);
    }
    // Depth overshoot drops 256 -> 192; stale EMA re-seeds at 96K -> 128; 2x overshoot -> 32; reset -> 128.
    assert(ctrl.observe_step(make_step(256, 96000, false), true, 520.0));
    assert(ctrl.current_rung() == 192);
    assert(ctrl.observe_step(make_step(192, 96256, false), true, 470.0));
    assert(ctrl.current_rung() == 128);
    assert(ctrl.observe_step(make_step(128, 96512, false), true, 860.0));
    assert(ctrl.current_rung() == 32);
    for (int i = 0; i < 3; ++i) assert(ctrl.observe_step(make_step(32, i * 32, false), true, 180.0));
    assert(ctrl.current_rung() == 128);

    // Sequential peel lookahead must ignore ineligible pending slots (TTS/REALTIME/WAIT_OTHER/incompatible).
    struct peel_stub {
        int32_t id;
        bool eligible;
    };
    const std::vector<peel_stub> gen = { {0, false}, {1, false} };
    const std::vector<peel_stub> f1  = { {0, false}, {1, false}, {2, false}, {3, true} };
    const std::vector<peel_stub> f2  = { {0, false}, {1, false}, {3, false}, {2, true} };
    assert(!server_lab::has_sequential_peel(f1, gen, [](const peel_stub & s) { return s.eligible; }, [](const peel_stub & s) { return s.id; }));
    assert(server_lab::has_sequential_peel(f2, gen, [](const peel_stub & s) { return s.eligible; }, [](const peel_stub & s) { return s.id; }));
}

int main() {
    test_l2_turns();
    test_l34_bounded_continuation_and_controller();
}
