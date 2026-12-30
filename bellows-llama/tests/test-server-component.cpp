#include "testing.h"

#include "../tools/server/server-chat.h"
#include "../tools/server/server-common.h"
#include "../tools/server/server-decision.h"
#include "../tools/server/server-lab.h"
#include "../tools/server/server-state-envelope.h"
#include "../tools/server/server-queue.h"
#include "../tools/server/server-realtime.h"
#include "../tools/server/server-schema.h"
#include "../tools/server/server-slot-sched.h"
#include "../tools/server/server-task.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// unit tests for server internal components, no model required
// NOTE: end-to-end tests live in tools/server/tests
// see skills/code-review/SKILL.md for more

//
// server_tokens (text only, has_mtmd = false)
//

static void test_server_tokens_basic(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3}, false);
    t.assert_equal("size", (size_t) 3, st.size());
    t.assert_true("not empty", !st.empty());
    t.assert_equal("operator[]", 2, st[1]);

    st.push_back(4);
    t.assert_equal("push_back", (size_t) 4, st.size());
    t.assert_true("get_tokens", st.get_tokens() == llama_tokens({1, 2, 3, 4}));

    st.insert({5, 6});
    t.assert_true("insert appends", st.get_tokens() == llama_tokens({1, 2, 3, 4, 5, 6}));

    st.set_token(0, 9);
    t.assert_equal("set_token", 9, st[0]);

    bool thrown = false;
    try {
        st.push_back(LLAMA_TOKEN_NULL);
    } catch (const std::exception &) {
        thrown = true;
    }
    t.assert_true("push_back(LLAMA_TOKEN_NULL) throws", thrown);
    t.assert_equal("size unchanged after throw", (size_t) 6, st.size());

    st.clear();
    t.assert_true("clear", st.empty());
}

static void test_server_tokens_pos(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3, 4, 5}, false);
    t.assert_equal("pos_next()", (llama_pos) 5, st.pos_next());
    t.assert_equal("pos_next(0)", (llama_pos) 0, st.pos_next(0));
    t.assert_equal("pos_next(3)", (llama_pos) 3, st.pos_next(3));

    t.assert_equal("size_up_to_pos(0)", (size_t) 0, st.size_up_to_pos(0));
    t.assert_equal("size_up_to_pos(3)", (size_t) 3, st.size_up_to_pos(3));
    t.assert_equal("size_up_to_pos clamps", (size_t) 5, st.size_up_to_pos(100));
}

static void test_server_tokens_keep_first(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3, 4, 5}, false);
    st.keep_first(5);
    t.assert_equal("keep all", (size_t) 5, st.size());
    st.keep_first(2);
    t.assert_true("keep 2", st.get_tokens() == llama_tokens({1, 2}));
    st.keep_first(0);
    t.assert_true("keep 0", st.empty());
}

static void test_server_tokens_common_prefix(testing & t) {
    server_tokens a(llama_tokens{1, 2, 3, 4}, false);
    server_tokens empty(llama_tokens{}, false);

    t.assert_equal("both empty",  (size_t) 0, empty.get_common_prefix(empty));
    t.assert_equal("one empty",   (size_t) 0, a.get_common_prefix(empty));
    t.assert_equal("identical",   (size_t) 4, a.get_common_prefix(a));
    t.assert_equal("diverge at 2", (size_t) 2, a.get_common_prefix(server_tokens(llama_tokens{1, 2, 9, 4}, false)));
    t.assert_equal("diverge at 0", (size_t) 0, a.get_common_prefix(server_tokens(llama_tokens{9, 2, 3, 4}, false)));
    t.assert_equal("b is prefix",  (size_t) 2, a.get_common_prefix(server_tokens(llama_tokens{1, 2}, false)));
    t.assert_equal("a is prefix",  (size_t) 4, a.get_common_prefix(server_tokens(llama_tokens{1, 2, 3, 4, 5, 6}, false)));
}

static void test_server_tokens_serialize(testing & t) {
    // same packing as slot save/restore in server-context.cpp
    auto pack = [](const std::vector<char> & data) {
        llama_tokens packed(data.size() / sizeof(llama_token));
        memcpy(packed.data(), data.data(), data.size());
        return packed;
    };

    t.test("roundtrip", [&](testing & t) {
        server_tokens st(llama_tokens{10, 20, 30}, false);
        std::vector<char> data = st.serialize();
        t.assert_equal("aligned to llama_token", (size_t) 0, data.size() % sizeof(llama_token));

        server_tokens restored = server_tokens::deserialize(pack(data), false);
        t.assert_true("tokens", restored.get_tokens() == st.get_tokens());
    });

    t.test("roundtrip empty", [&](testing & t) {
        server_tokens st(llama_tokens{}, false);
        server_tokens restored = server_tokens::deserialize(pack(st.serialize()), false);
        t.assert_true("empty", restored.empty());
    });

    t.test("legacy plain token list", [&](testing & t) {
        server_tokens restored = server_tokens::deserialize(llama_tokens{7, 8, 9}, false);
        t.assert_true("tokens", restored.get_tokens() == llama_tokens({7, 8, 9}));
    });

    auto expect_throw = [](testing & t, const std::string & msg, const llama_tokens & packed) {
        bool thrown = false;
        try {
            server_tokens::deserialize(packed, false);
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true(msg, thrown);
    };

    t.test("corrupted", [&](testing & t) {
        llama_tokens good = pack(server_tokens(llama_tokens{10, 20, 30}, false).serialize());

        llama_tokens bad_version = good;
        bad_version[1] = 999;
        expect_throw(t, "bad version", bad_version);

        llama_tokens truncated = good;
        truncated.pop_back();
        expect_throw(t, "truncated", truncated);

        llama_tokens trailing = good;
        trailing.push_back(42);
        expect_throw(t, "trailing data", trailing);

        llama_tokens huge_count = good;
        huge_count[2] = 0x7fffffff;
        expect_throw(t, "huge token count", huge_count);

        expect_throw(t, "marker only", llama_tokens{LLAMA_TOKEN_NULL});
    });
}

static void test_server_tokens_clone(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3}, false);
    server_tokens cl = st.clone();
    cl.push_back(4);
    t.assert_equal("original untouched", (size_t) 3, st.size());
    t.assert_equal("clone grew", (size_t) 4, cl.size());
    t.assert_true("get_text_tokens", cl.get_text_tokens() == llama_tokens({1, 2, 3, 4}));
}

static void test_server_tokens(testing & t) {
    t.test("basic",         test_server_tokens_basic);
    t.test("pos",           test_server_tokens_pos);
    t.test("keep_first",    test_server_tokens_keep_first);
    t.test("common_prefix", test_server_tokens_common_prefix);
    t.test("serialize",     test_server_tokens_serialize);
    t.test("clone",         test_server_tokens_clone);
}

//
// string / json helpers
//

static void test_utf8(testing & t) {
    t.test("validate_utf8", [](testing & t) {
        t.assert_equal("empty",            (size_t) 0, validate_utf8(""));
        t.assert_equal("ascii",            (size_t) 3, validate_utf8("abc"));
        t.assert_equal("full 2-byte",      (size_t) 3, validate_utf8("a\xC3\xA9"));
        t.assert_equal("full 3-byte",      (size_t) 4, validate_utf8("a\xE2\x82\xAC"));
        t.assert_equal("full 4-byte",      (size_t) 5, validate_utf8("a\xF0\x9F\x98\x80"));
        t.assert_equal("cut 2-byte (1/2)", (size_t) 1, validate_utf8("a\xC3"));
        t.assert_equal("cut 3-byte (1/3)", (size_t) 1, validate_utf8("a\xE2"));
        t.assert_equal("cut 3-byte (2/3)", (size_t) 1, validate_utf8("a\xE2\x82"));
        t.assert_equal("cut 4-byte (1/4)", (size_t) 1, validate_utf8("a\xF0"));
        t.assert_equal("cut 4-byte (2/4)", (size_t) 1, validate_utf8("a\xF0\x9F"));
        t.assert_equal("cut 4-byte (3/4)", (size_t) 1, validate_utf8("a\xF0\x9F\x98"));
        t.assert_equal("cut only",         (size_t) 0, validate_utf8("\xF0\x9F\x98"));
        t.assert_equal("full then cut",    (size_t) 4, validate_utf8("\xF0\x9F\x98\x80\xC3"));
    });

    t.test("realtime text split across tokens", [](testing & t) {
        common_chat_input pending;
        pending.append("a\xE6", 1);
        const auto first = server_realtime_take_text(pending);
        t.assert_equal("complete prefix", std::string("a"), first.text);
        pending.append("\xB5", 2);
        t.assert_true("still incomplete", server_realtime_take_text(pending).empty());
        pending.append("\x84", 3);
        const auto last = server_realtime_take_text(pending);
        t.assert_true("valid delta", is_valid_utf8(last.text));
        t.assert_equal("joined text", std::string("a\xE6\xB5\x84"), first.text + last.text);
        t.assert_true("token alignment", last.tokens == llama_tokens({LLAMA_TOKEN_NULL, 2, 3}));
        t.assert_true("drained", pending.empty());
    });

    t.test("is_valid_utf8", [](testing & t) {
        t.assert_true("empty",          is_valid_utf8(""));
        t.assert_true("ascii",          is_valid_utf8("hello"));
        t.assert_true("multi-byte",     is_valid_utf8("\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80"));
        t.assert_true("truncated",      !is_valid_utf8("\xE2\x82"));
        t.assert_true("bad cont. byte", !is_valid_utf8("\xC3\x41"));
        t.assert_true("lone cont. byte", !is_valid_utf8("\x80"));
        t.assert_true("invalid lead",   !is_valid_utf8("\xFF"));
    });
}

static void test_sse(testing & t) {
    t.test("oai", [](testing & t) {
        t.assert_equal("single", std::string("data: {\"a\":1}\n\n"), format_oai_sse(json{{"a", 1}}));
        t.assert_equal("array",  std::string("data: {\"a\":1}\n\ndata: {\"b\":2}\n\n"),
                format_oai_sse(json::array({json{{"a", 1}}, json{{"b", 2}}})));
        t.assert_equal("invalid utf8 replaced", std::string("data: \"x\xEF\xBF\xBD\"\n\n"), format_oai_sse(json("x\xC3")));
    });

    t.test("oai_resp", [](testing & t) {
        json ev = {{"event", "response.created"}, {"data", {{"id", "r1"}}}};
        t.assert_equal("single", std::string("event: response.created\ndata: {\"id\":\"r1\"}\n\n"), format_oai_resp_sse(ev));
        t.assert_equal("array",  std::string("event: response.created\ndata: {\"id\":\"r1\"}\n\nevent: response.created\ndata: {\"id\":\"r1\"}\n\n"),
                format_oai_resp_sse(json::array({ev, ev})));
    });

    t.test("anthropic", [](testing & t) {
        json ev = {{"event", "message_start"}, {"data", {{"type", "message_start"}}}};
        t.assert_equal("with event", std::string("event: message_start\ndata: {\"type\":\"message_start\"}\n\n"), format_anthropic_sse(ev));
        t.assert_equal("data only",  std::string("data: {\"type\":\"ping\"}\n\n"), format_anthropic_sse(json{{"type", "ping"}}));
    });
}

static void test_json_helpers(testing & t) {
    t.test("json_is_array_of_numbers", [](testing & t) {
        t.assert_true("ints",         json_is_array_of_numbers(json::array({1, 2, 3})));
        t.assert_true("empty array",  json_is_array_of_numbers(json::array()));
        t.assert_true("float",        !json_is_array_of_numbers(json::array({1, 2.5})));
        t.assert_true("string",       !json_is_array_of_numbers(json::array({1, "a"})));
        t.assert_true("not an array", !json_is_array_of_numbers(json(1)));
    });

    t.test("json_is_array_of_mixed_numbers_strings", [](testing & t) {
        t.assert_true("mixed",        json_is_array_of_mixed_numbers_strings(json::array({"a", 1})));
        t.assert_true("numbers only", !json_is_array_of_mixed_numbers_strings(json::array({1, 2})));
        t.assert_true("strings only", !json_is_array_of_mixed_numbers_strings(json::array({"a", "b"})));
        t.assert_true("empty",        !json_is_array_of_mixed_numbers_strings(json::array()));
    });

    t.test("json_is_array_and_contains_numbers", [](testing & t) {
        t.assert_true("contains",     json_is_array_and_contains_numbers(json::array({"a", 1})));
        t.assert_true("strings only", !json_is_array_and_contains_numbers(json::array({"a"})));
        t.assert_true("not an array", !json_is_array_and_contains_numbers(json(1)));
    });

    t.test("json_get_nested_values", [](testing & t) {
        json js = {{"a", {{"b", {{"c", 1}}}}}, {"x", 2}};
        json res = json_get_nested_values({"a/b/c", "x", "a/b", "a/missing", "x/y"}, js);
        t.assert_equal("nested",  1, res.at("a/b/c").get<int>());
        t.assert_equal("top",     2, res.at("x").get<int>());
        t.assert_true("object",   res.at("a/b") == json{{"c", 1}});
        t.assert_true("missing",  !res.contains("a/missing"));
        t.assert_true("not obj",  !res.contains("x/y"));
        t.assert_equal("count", (size_t) 3, res.size());
    });
}

//
// server_prompt
//

static void test_server_prompt_reuse(testing & t) {
    // 110 text tokens, the position of a token is its index
    auto make_prompt = [](std::vector<std::array<llama_pos, 2>> checkpoints) {
        llama_tokens toks(110);
        for (size_t i = 0; i < toks.size(); i++) {
            toks[i] = 100 + (llama_token) i;
        }

        server_prompt res;
        res.tokens = server_tokens(toks, false);
        for (const auto & range : checkpoints) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            ckpt->pos_min  = range[0];
            ckpt->pos_max  = range[1];
            ckpt->n_tokens = range[1] + 1;
            res.checkpoints.push_back(std::move(ckpt));
        }
        return res;
    };

    t.test("recurrent", [&](testing & t) {
        // a recurrent state holds one position: the live state is at 109, n_swa is 0
        const auto prompt = make_prompt({{95, 95}, {99, 99}, {105, 105}});
        const llama_pos pos_min = 109;

        auto res = prompt.get_reuse(110, true, 0, pos_min);
        t.assert_true("new tokens after the prompt, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("new tokens after the prompt, n_past", 110, res.n_past);

        res = prompt.get_reuse(110, false, 0, pos_min);
        t.assert_true("same prompt, last checkpoint", res.ckpt && res.ckpt->pos_max == 105);
        t.assert_equal("same prompt, n_past", 106, res.n_past);
        t.assert_equal("same prompt, pos_next", 106, res.pos_next);

        // the closest checkpoint before the new tokens is used, the one after them is not
        res = prompt.get_reuse(104, true, 0, pos_min);
        t.assert_true("cut at 104, checkpoint", res.ckpt && res.ckpt->pos_max == 99);
        t.assert_equal("cut at 104, n_past", 100, res.n_past);
        t.assert_equal("cut at 104, pos_next", 100, res.pos_next);

        // the state at 99 already holds the token at 99, it cannot be used to process it again
        res = prompt.get_reuse(99, true, 0, pos_min);
        t.assert_true("cut at 99, checkpoint", res.ckpt && res.ckpt->pos_max == 95);
        t.assert_equal("cut at 99, n_past", 96, res.n_past);

        res = prompt.get_reuse(50, true, 0, pos_min);
        t.assert_true("cut at 50, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("cut at 50, n_past", 0, res.n_past);
        t.assert_equal("cut at 50, pos_next", 0, res.pos_next);
    });

    t.test("swa", [&](testing & t) {
        // n_swa is 8: the live state starts at 102, the checkpoint holds the positions 92 to 99
        const auto prompt = make_prompt({{92, 99}});
        const llama_pos pos_min = 102;

        auto res = prompt.get_reuse(110, true, 8, pos_min);
        t.assert_true("new tokens after the prompt, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("new tokens after the prompt, n_past", 110, res.n_past);

        // the token at 104 needs the positions 97 to 103, the live state starts too late for a cut at 104
        res = prompt.get_reuse(104, true, 8, pos_min);
        t.assert_true("cut at 104, checkpoint", res.ckpt != nullptr);
        t.assert_equal("cut at 104, n_past", 99, res.n_past);
        t.assert_equal("cut at 104, pos_next", 99, res.pos_next);

        res = prompt.get_reuse(95, true, 8, pos_min);
        t.assert_true("cut at 95, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("cut at 95, n_past", 0, res.n_past);
    });
}

static void test_lora_helpers(testing & t) {
    // only pointer identity is used, never dereferenced
    auto * p0 = reinterpret_cast<llama_adapter_lora *>(0x10);
    auto * p1 = reinterpret_cast<llama_adapter_lora *>(0x20);

    auto make = [](llama_adapter_lora * ptr, float scale) {
        common_adapter_lora_info info;
        info.scale = scale;
        info.ptr   = ptr;
        return info;
    };

    t.test("parse_lora_request", [](testing & t) {
        auto res = parse_lora_request(json::array({
            json{{"id", 0}, {"scale", 0.5}},
            json{{"id", 2}, {"scale", 1.0}},
            json{{"id", 0}, {"scale", 0.25}}, // last one wins
        }));
        t.assert_equal("count", (size_t) 2, res.size());
        t.assert_equal("id 0", 0.25f, res.at(0));
        t.assert_equal("id 2", 1.0f,  res.at(2));

        auto defaults = parse_lora_request(json::array({json::object()}));
        t.assert_equal("default id/scale", 0.0f, defaults.at(-1));
    });

    t.test("are_lora_equal", [&](testing & t) {
        t.assert_true("both empty",   are_lora_equal({}, {}));
        t.assert_true("same",         are_lora_equal({make(p0, 1.0f)}, {make(p0, 1.0f)}));
        t.assert_true("diff scale",   !are_lora_equal({make(p0, 1.0f)}, {make(p0, 0.5f)}));
        t.assert_true("diff ptr",     !are_lora_equal({make(p0, 1.0f)}, {make(p1, 1.0f)}));
        t.assert_true("diff size",    !are_lora_equal({make(p0, 1.0f)}, {}));
    });

    t.test("lora_should_clear_cache", [&](testing & t) {
        // the adapter pointer is only read when the configs differ
        t.assert_true("both empty", !lora_should_clear_cache({}, {}));
        t.assert_true("same",       !lora_should_clear_cache({make(p0, 1.0f)}, {make(p0, 1.0f)}));
        t.assert_true("to no lora", lora_should_clear_cache({make(p0, 0.0f)}, {}));
    });

    t.test("lora_get_enabled_ids", [&](testing & t) {
        auto ids = lora_get_enabled_ids({make(p0, 0.0f), make(p1, 0.5f), make(p0, -1.0f), make(p1, 2.0f)});
        t.assert_true("ids", ids == std::vector<size_t>({1, 3}));
    });
}

//
// server_pipe
//

static void test_server_pipe(testing & t) {
    auto stop_now = []() { return true; };

    t.test("drain then eof", [](testing & t) {
        server_pipe<int> p;
        t.assert_true("write 1", p.write(1));
        t.assert_true("write 2", p.write(2));
        p.close_write();

        int v = 0;
        t.assert_true("read 1", p.read(v, nullptr) && v == 1);
        t.assert_true("read 2", p.read(v, nullptr) && v == 2);
        t.assert_true("eof", !p.read(v, nullptr));
    });

    t.test("broken pipe", [](testing & t) {
        server_pipe<int> p;
        p.close_read();
        t.assert_true("write fails", !p.write(1));
    });

    t.test("max_size drops oldest", [](testing & t) {
        server_pipe<int> p;
        p.max_size = 2;
        p.write(1);
        p.write(2);
        p.write(3);
        p.close_write();

        int v = 0;
        t.assert_true("read 2", p.read(v, nullptr) && v == 2);
        t.assert_true("read 3", p.read(v, nullptr) && v == 3);
        t.assert_true("eof", !p.read(v, nullptr));
    });

    t.test("queued data wins over should_stop", [&](testing & t) {
        server_pipe<int> p;
        p.write(1);
        int v = 0;
        t.assert_true("read", p.read(v, stop_now) && v == 1);
    });

    t.test("should_stop closes the pipe", [&](testing & t) {
        server_pipe<int> p;
        int v = 0;
        t.assert_true("read stopped", !p.read(v, stop_now));
        t.assert_true("write fails", !p.write(1));
    });

    t.test("should_stop as deadline keeps the pipe open", [&](testing & t) {
        server_pipe<int> p;
        int v = 0;
        t.assert_true("read stopped", !p.read(v, stop_now, /* close_on_stop */ false));
        t.assert_true("write ok", p.write(1));
        t.assert_true("read again", p.read(v, nullptr) && v == 1);
    });

    t.test("cross thread", [](testing & t) {
        constexpr int n = 1000;
        server_pipe<int> p;
        std::thread producer([&]() {
            for (int i = 0; i < n; i++) {
                int x = i;
                p.write(std::move(x));
            }
            p.close_write();
        });

        int v = 0;
        int count = 0;
        bool in_order = true;
        while (p.read(v, nullptr)) {
            in_order &= v == count;
            count++;
        }
        producer.join();

        t.assert_equal("count", n, count);
        t.assert_true("in order", in_order);
    });
}

//
// server_response
//

static void test_server_response_terminate(testing & t) {
    auto is_unavailable = [](const server_task_result_ptr & res) {
        const auto * err = dynamic_cast<const server_task_result_error *>(res.get());
        return err != nullptr && err->err_type == ERROR_TYPE_UNAVAILABLE;
    };
    auto post_completion = [](server_response_reader & rd) {
        server_task task(SERVER_TASK_TYPE_COMPLETION);
        task.id = rd.get_new_id();
        rd.post_task(std::move(task));
    };
    auto stop_now = []() { return true; };

    server_queue    queue_tasks;
    server_response queue_results;

    // task loop is not running, so no result will ever be sent
    server_response_reader rd(queue_tasks, queue_results, 1);
    post_completion(rd);
    queue_results.terminate();
    t.assert_true("waiting reader gets an error", is_unavailable(rd.next(stop_now)));

    server_response_reader rd_late(queue_tasks, queue_results, 1);
    post_completion(rd_late);
    t.assert_true("reader added later gets an error", is_unavailable(rd_late.next(stop_now)));
}

//
// server_decision_escape_special_tokens
//

// "<|name|>" with U+00A6 in place of "|"
static std::string escaped(const std::string & name) {
    return "<\xC2\xA6" + name + "\xC2\xA6>";
}

static void test_decision_escape(testing & t) {
    t.test("cases", [](testing & t) {
        const std::vector<std::pair<std::string, std::string>> cases = {
            { "",                 ""                               },
            { "no tokens",        "no tokens"                      },
            { "<|im_start|>user", escaped("im_start") + "user"     },
            { "<|a_1|><|B|>",     escaped("a_1") + escaped("B")    },
            { "<|<|a|>",          "<|" + escaped("a")              },
            { "<|a|>|>",          escaped("a") + "|>"              },
            { "<||>",             "<||>"                           },
            { "<|a b|>",          "<|a b|>"                        },
            { "<|a|b|>",          "<|a|b|>"                        },
            { "<|caf\xC3\xA9|>",  "<|caf\xC3\xA9|>"                },
            { "<|abc",            "<|abc"                          },
        };
        for (const auto & [text, expected] : cases) {
            t.assert_equal(text, expected, server_decision_escape_special_tokens(text));
        }
    });

    // every string of up to 6 chars from "<|>a-" gives the text of the regex
    t.test("same as std::regex", [](testing & t) {
        static const std::regex re_special("<\\|([A-Za-z0-9_]+)\\|>");
        const std::string chars = "<|>a-";
        size_t n_strings = 0;
        size_t n_diff    = 0;
        for (size_t len = 0; len <= 6; len++) {
            size_t n = 1;
            for (size_t k = 0; k < len; k++) {
                n *= chars.size();
            }
            for (size_t idx = 0; idx < n; idx++) {
                std::string text;
                for (size_t k = 0, v = idx; k < len; k++, v /= chars.size()) {
                    text += chars[v % chars.size()];
                }
                if (server_decision_escape_special_tokens(text) != std::regex_replace(text, re_special, "<\xC2\xA6$1\xC2\xA6>")) {
                    n_diff++;
                }
                n_strings++;
            }
        }
        t.assert_equal("strings that differ, of " + std::to_string(n_strings), (size_t) 0, n_diff);
    });

    // std::regex overflowed the stack on these
    t.test("long input", [](testing & t) {
        const std::string name(1000000, 'a');
        t.assert_true("not closed", server_decision_escape_special_tokens("<|" + name) == "<|" + name);
        t.assert_true("closed", server_decision_escape_special_tokens("<|" + name + "|>") == escaped(name));
    });
}

static void test_rerank_template(testing & t) {
    struct test_case {
        const char * name;
        std::string tmpl;
        std::string query;
        std::string doc;
        std::string expected;
    };
    const test_case cases[] = {
        {"plain inputs", "Q: {query}\nD: {document}", "query", "doc", "Q: query\nD: doc"},
        {"document placeholder in query", "Q: {query}\nD: {document}", "Explain {document}.", "doc", "Q: Explain {document}.\nD: doc"},
        {"query placeholder in query", "{query}|{document}", "{query}", "doc", "{query}|doc"},
        {"placeholders in both inputs", "{query}|{document}", "{query} {document}", "{query} {document}", "{query} {document}|{query} {document}"},
        {"repeated placeholders", "{query}|{document}|{query}|{document}", "{document}", "doc", "{document}|doc|{document}|doc"},
        {"adjacent reversed placeholders", "{document}{query}", "query", "doc", "docquery"},
        {"query only", "{query}", "{document}", "doc", "{document}"},
        {"document only", "{document}", "query", "{query}", "{query}"},
        {"no placeholders", "fixed", "{document}", "{query}", "fixed"},
        {"unknown and incomplete placeholders", "{unknown}|{query}|{document}|{query", "query", "doc", "{unknown}|query|doc|{query"},
        {"nested braces", "{{query}}|{{document}}", "query", "doc", "{query}|{doc}"},
        {"placeholder formed at boundary", "{query}ument}", "{doc", "doc", "{document}"},
        {"empty inputs", "Q: {query}\nD: {document}", "", "", "Q: \nD: "},
        {"empty template", "", "query", "doc", ""},
    };
    for (const auto & test : cases) {
        t.assert_equal(test.name, test.expected, format_rerank_template(test.tmpl, test.query, test.doc));
    }
}

//
// server_decision_context::format_answer, 2 class scores (minicpm-ocr-jev)
//

static void test_decision_class_scores(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_MINICPM_OCR_JEV;

    const server_decision_question choice = {"q", SERVER_DECISION_QUESTION_CHOICE, json(), {{"0", json()}, {"1", json()}}};
    const server_decision_question noul   = {"q", SERVER_DECISION_QUESTION_NOUL,   json(), {{"false", json()}, {"true", json()}}};

    const std::vector<std::pair<float, float>> cases = {
        {0.0f, 0.0f}, {-1.5f, 2.25f}, {3.0f, -0.5f}, {80.0f, -80.0f}, {1000.0f, 1001.0f},
    };
    for (const auto & [z0, z1] : cases) {
        const double p1  = 1.0 / (1.0 + std::exp((double) z0 - (double) z1));
        const json   a   = ctx.format_answer(choice, {{z0, z1}});
        const double ap0 = a.at("probabilities").at("0").get<double>();
        const double ap1 = a.at("probabilities").at("1").get<double>();
        t.assert_true("p1", std::fabs(ap1 - p1) <= 1e-6);
        t.assert_true("sum", std::fabs(ap0 + ap1 - 1.0) <= 1e-9);
        // a tie picks the first class
        t.assert_equal("choice", std::string(z1 > z0 ? "1" : "0"), a.at("choice").get<std::string>());
        t.assert_true("confidence", std::fabs(a.at("confidence").get<double>() - (2.0 * std::max(ap0, ap1) - 1.0)) <= 1e-9);

        const json n = ctx.format_answer(noul, {{z0, z1}});
        t.assert_true("noul is p1", n.at("noul").get<double>() == ap1);
    }

    for (const float bad : {std::nanf(""), INFINITY}) {
        bool thrown = false;
        try {
            ctx.format_answer(choice, {{bad, 0.0f}});
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true("nan or +inf", thrown);
    }
}

//
// server_decision_context::parse_questions / parse_state, the request checks of minicpm-ocr-jev
//

static void test_decision_ocr_jev_validation(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_MINICPM_OCR_JEV;

    // only base64-decoded, the image itself is not parsed here
    const std::string image = "data:image/png;base64,AAAA";

    const json choice = {
        {"type",     "choice"},
        {"criteria", json{{"0", nullptr}, {"1", nullptr}}},
    };
    const auto questions_of = [](const json & question) {
        return json{{"state", "some OCR text"}, {"questions", json{{"q", question}}}};
    };
    const auto files_of = [&](size_t n) {
        json files = json::array();
        for (size_t i = 0; i < n; i++) {
            files.push_back(image);
        }
        return json{{"state", "some OCR text"}, {"files", files}};
    };

    const auto reject_questions = [&](const char * name, const json & body, const std::string & expected) {
        std::string error;
        try {
            ctx.parse_questions(body, false);
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        t.assert_true(std::string(name) + ": " + error, error.find(expected) != std::string::npos);
    };
    const auto reject_state = [&](const char * name, const json & body, const std::string & expected) {
        std::vector<raw_buffer> files;
        std::string error;
        try {
            ctx.parse_state(body, files);
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        t.assert_true(std::string(name) + ": " + error, error.find(expected) != std::string::npos);
    };

    reject_state("state is text", {{"state", 42}}, "\"state\" must be the OCR text");

    // one fixed question, no instructions
    reject_questions("one question", {{"state", "x"}, {"questions", json{{"a", choice}, {"b", choice}}}},
        "answers exactly one question");
    reject_questions("no instructions",
        questions_of(json{{"type", "choice"}, {"instructions", "judge it"}, {"criteria", json{{"0", nullptr}, {"1", nullptr}}}}),
        "\"instructions\" is not used by this model");

    // the classes are fixed, so are the criteria
    reject_questions("criteria are the classes",
        questions_of(json{{"type", "choice"}, {"criteria", json{{"yes", nullptr}, {"no", nullptr}}}}),
        "\"criteria\" must be {\"0\": null, \"1\": null}");
    reject_questions("noul without criteria",
        questions_of(json{{"type", "noul"}, {"criteria", json{{"false", "no"}, {"true", "yes"}}}}),
        "\"criteria\" is not supported for a noul question");
    reject_questions("choice or noul only",
        questions_of(json{{"type", "score"}, {"criteria", json::array({"low", "high"})}}),
        "only choice and noul questions are supported");

    // the prompt has the original image, then the one rendered from the OCR text
    reject_state("two images", files_of(1), "this model needs exactly 2 images");
    reject_state("two images, three given", files_of(3), "this model needs exactly 2 images");
}

// server_decision_context::parse_state: "images" and "audio" are aliases of "files"
//

static void test_decision_media_fields(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_CLEF_OMNI;

    // only base64-decoded, the media itself is not parsed here
    const std::string image = "data:image/png;base64,AAAA";
    const std::string audio = "data:audio/wav;base64,AQID";

    std::vector<raw_buffer> files;
    ctx.parse_state({{"state", "x"}, {"audio", json::array({audio})}}, files);
    t.assert_equal("audio is read", (size_t) 1, files.size());
    t.assert_true("audio content", files[0] == raw_buffer({1, 2, 3}));

    files.clear();
    ctx.parse_state({{"state", "x"}, {"files", json::array({image})}, {"images", json::array({image})}, {"audio", json::array({audio})}}, files);
    t.assert_equal("all fields are read", (size_t) 3, files.size());
    t.assert_true("audio after files and images", files[2] == raw_buffer({1, 2, 3}));

    files.clear();
    ctx.parse_state({{"state", "x"}, {"audio", nullptr}}, files);
    t.assert_true("null audio", files.empty());

    std::string error;
    try {
        ctx.parse_state({{"state", "x"}, {"audio", audio}}, files);
    } catch (const std::invalid_argument & e) {
        error = e.what();
    }
    t.assert_true("audio must be an array: " + error, error.find("\"audio\" must be an array") != std::string::npos);
}

// server_decision_context::parse_questions / split_sets of lfm3-d1
//

static void test_decision_d1_number_range(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_LFM3_D1;

    const auto parse = [&](const json & range, const json & step) {
        json question = {{"type", "number"}, {"instructions", "How many?"}, {"range", range}};
        if (!step.is_null()) {
            question["step"] = step;
        }
        return ctx.parse_questions({{"state", "x"}, {"questions", json{{"q", question}}}}, false).at(0).n_values;
    };
    t.assert_equal("one value per step", (size_t) 21, parse(json::array({0, 20}), 1));
    t.assert_equal("no step", (size_t) 128, parse(json::array({0, 20}), nullptr));
    // more steps than a size_t can hold
    t.assert_equal("1e20 steps", (size_t) 128, parse(json::array({0, 1e20}), 1));
    t.assert_equal("1e300 steps", (size_t) 128, parse(json::array({0, 1e300}), 1));

    const auto rejects = [&](const char * name, const json & range, const json & step) {
        bool thrown = false;
        try {
            parse(range, step);
        } catch (const std::invalid_argument &) {
            thrown = true;
        }
        t.assert_true(name, thrown);
    };
    rejects("the width of the range overflows", json::array({-1.7e308, 1.7e308}), nullptr);
    rejects("no step fits in the range", json::array({0, 1e-300}), 1e300);
}

static void test_decision_d1_split_sets(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_LFM3_D1;

    const std::vector<server_decision_question> questions(5);
    const std::vector<size_t> n_tokens = { 100, 50, 50, 50, 200, 50 }; // the state, then each question
    const auto split = [&](size_t n_ubatch, size_t set_size = 0) {
        server_decision_params params;
        params.set_size = set_size;
        return ctx.split_sets(questions, params, n_tokens, n_ubatch);
    };
    using ends = std::vector<size_t>;
    t.assert_true("all in one set",               split(500)    == ends({ 5 }));
    t.assert_true("largest size that fits",       split(499)    == ends({ 4, 5 }));
    t.assert_true("every set must fit",           split(350)    == ends({ 3, 5 }));
    t.assert_true("a question too large alone",   split(250)    == ends({ 1, 2, 3, 4, 5 }));
    t.assert_true("set_size of the request kept", split(250, 5) == ends({ 5 }));

    std::vector<server_task> tasks(2);
    tasks[0].decision.attn_scope = { 0, 0, 0, 1, 1, 2 };
    tasks[1].decision.attn_scope = { 0, 0, 0, 1, 1, 1 };
    t.assert_true("tokens of the sets", server_decision_set_tokens(tasks) == std::vector<size_t>({ 3, 2, 1, 3 }));
}

// server_decision_context: the recursive functions stop at RECURSIVE_LIMIT
//

static void test_decision_depth(testing & t) {
    const auto prepare = [](size_t depth) {
        server_decision_context ctx;
        ctx.type = COMMON_DECISION_TYPE_H2O_LIGHTNING; // the state goes through decision_py_dump
        std::string error;
        try {
            ctx.prepare_state(json::parse(std::string(depth, '[') + std::string(depth, ']')));
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        return error;
    };
    t.test("state at the limit", [&](testing & t) {
        const std::string error = prepare(128);
        t.assert_true("accepted: " + error, error.empty());
    });
    t.test("deep state", [&](testing & t) {
        const std::string error = prepare(1000);
        t.assert_true("rejected as nested: " + error, error.find("nested more than 128 levels deep") != std::string::npos);
    });
}

//
// server_decision_context: the joint head reads media grouped by kind (images, then audio, then video)
//

static std::vector<uint8_t> make_wav_16khz(size_t n_samples) {
    std::vector<uint8_t> b(44 + 2 * n_samples, 0);
    const auto put32 = [&](size_t o, uint32_t v) { b[o] = v; b[o + 1] = v >> 8; b[o + 2] = v >> 16; b[o + 3] = v >> 24; };
    const auto put16 = [&](size_t o, uint16_t v) { b[o] = v; b[o + 1] = v >> 8; };
    memcpy(b.data(),      "RIFF", 4);
    put32(4,  36 + (uint32_t) (2 * n_samples));
    memcpy(b.data() +  8, "WAVEfmt ", 8);
    put32(16, 16);             // fmt chunk size
    put16(20, 1);              // PCM
    put16(22, 1);              // channels
    put32(24, 16000);          // sample rate
    put32(28, 16000 * 2);      // byte rate
    put16(32, 2);              // block align
    put16(34, 16);             // bits per sample
    memcpy(b.data() + 36, "data", 4);
    put32(40, (uint32_t) (2 * n_samples));
    return b;
}

static void test_decision_media_order(testing & t) {
    const mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();

    const std::vector<uint8_t> png = { // a 1x1 grayscale PNG
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
        0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x00, 0x00, 0x00, 0x00, 0x3a, 0x7e, 0x9b,
        0x55, 0x00, 0x00, 0x00, 0x0a, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x60, 0x00, 0x00, 0x00,
        0x02, 0x00, 0x01, 0x48, 0xaf, 0xa4, 0x71, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae,
        0x42, 0x60, 0x82,
    };
    const raw_buffer image   = png;
    const raw_buffer audio_a = make_wav_16khz(16);
    const raw_buffer audio_b = make_wav_16khz(32);

    // the detector recognizes the buffers, so the test exercises the real grouping
    mtmd_helper_media_meta meta;
    t.assert_true("image detected", mtmd_helper_get_media_meta(image.data(),   image.size(),   opt, &meta) == 0 && meta.type == MTMD_HELPER_MEDIA_TYPE_IMAGE);
    t.assert_true("audio detected", mtmd_helper_get_media_meta(audio_a.data(), audio_a.size(), opt, &meta) == 0 && meta.type == MTMD_HELPER_MEDIA_TYPE_AUDIO);

    // images come first even when the request lists audio first
    const std::vector<raw_buffer> grouped = decision_order_media({audio_a, image}, opt);
    t.assert_equal("count", (size_t) 2, grouped.size());
    t.assert_true("image first", grouped[0] == image);
    t.assert_true("audio last",  grouped[1] == audio_a);

    // the order within a kind is kept
    const std::vector<raw_buffer> stable = decision_order_media({audio_b, image, audio_a}, opt);
    t.assert_equal("stable count", (size_t) 3, stable.size());
    t.assert_true("stable image first", stable[0] == image);
    t.assert_true("stable audio order", stable[1] == audio_b && stable[2] == audio_a);

    // a decoder that reads any buffer as a video, the built-in one needs ffmpeg
    static int decoder_state = 0;
    mtmd_helper_video_decoder decoder = {};
    decoder.open = [](void *, const char *, const unsigned char *, size_t, mtmd_helper_video_stream_info * info) -> void * {
        *info = {16, 16, 2.0f, 4, 2.0f, 0, 0};
        return &decoder_state;
    };
    decoder.read_frame = [](void *, unsigned char *, uint32_t, uint32_t) { return false; };
    decoder.close      = [](void *) {};

    mtmd_helper_init_opt opt_video = opt;
    opt_video.video_params.decoder = &decoder;

    const raw_buffer video = {'v', 'i', 'd', 'e', 'o'};
    t.assert_true("video detected", mtmd_helper_get_media_meta(video.data(), video.size(), opt_video, &meta) == 0 && meta.type == MTMD_HELPER_MEDIA_TYPE_VIDEO);

    const std::vector<raw_buffer> with_video = decision_order_media({video, audio_a, image}, opt_video);
    t.assert_true("video last", with_video.size() == 3 && with_video[0] == image && with_video[1] == audio_a && with_video[2] == video);

    // cloudflare-clef-omni
    std::string error;
    try {
        decision_order_media({image, video}, opt_video, false);
    } catch (const std::invalid_argument & e) {
        error = e.what();
    }
    t.assert_true("video rejected: " + error, error.find("video input is not supported") != std::string::npos);
    t.assert_equal("no video, nothing rejected", (size_t) 2, decision_order_media({audio_a, image}, opt_video, false).size());
}

// DRY sequence breakers
//

static void test_dry_sequence_breakers(testing & t) {
    common_params params_base;

    const auto eval = [&](const json & data) {
        return server_schema::eval_llama_cmpl_schema(nullptr, params_base, {}, data);
    };

    {
        json data;
        data["dry_sequence_breakers"] = json::array({"ab", "ab", "cd", "ab"});
        const auto params = eval(data);
        const std::vector<std::string> expected = {"ab", "cd"};
        t.assert_true("duplicates removed, order kept", params.sampling.dry_sequence_breakers == expected);
    }

    {
        std::vector<std::string> many;
        for (int i = 0; i <= LLAMA_DRY_MAX_SEQ_BREAKERS; ++i) {
            many.push_back("b" + std::to_string(i));
        }
        json data;
        data["dry_sequence_breakers"] = many;

        bool thrown = false;
        try {
            eval(data);
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true("more than the cap is rejected", thrown);
    }
}

static void test_stop_strings(testing & t) {
    common_params params_base;

    const auto eval = [&](const json & data) {
        return server_schema::eval_llama_cmpl_schema(nullptr, params_base, {}, data);
    };

    {
        json data;
        data["stop"] = "";
        t.assert_true("empty string is ignored", eval(data).antiprompt.empty());
    }

    {
        json data;
        data["stop"] = json::array({""});
        t.assert_true("empty string in array is ignored", eval(data).antiprompt.empty());
    }

    {
        json data;
        data["stop"] = json::array({"", "zzz"});
        const std::vector<std::string> expected = {"zzz"};
        t.assert_true("only non-empty strings are kept", eval(data).antiprompt == expected);
    }

    {
        params_base.antiprompt = {"User:"};
        json data;
        data["stop"] = json::array({""});
        const std::vector<std::string> expected = {"User:"};
        t.assert_true("falls back to CLI defaults", eval(data).antiprompt == expected);
    }
}

//
// glob_match
//

static void test_glob_match(testing & t) {
    t.test("patterns", [](testing & t) {
        t.assert_true("literal", glob_match("src/main.cpp", "src/main.cpp"));
        t.assert_true("star", glob_match("src/*.cpp", "src/main.cpp"));
        t.assert_true("star stops at /", !glob_match("*.cpp", "src/main.cpp"));
        t.assert_true("double star", glob_match("**/*.cpp", "a/b/c/main.cpp"));
        t.assert_true("double star at end", glob_match("src/**", "src/a/b"));
        t.assert_true("question mark", glob_match("ma?n.cpp", "main.cpp"));
        t.assert_true("question mark not /", !glob_match("a?b", "a/b"));
        t.assert_true("class", glob_match("[a-c]x", "bx"));
        t.assert_true("negated class", !glob_match("[!a-c]x", "bx"));
        t.assert_true("unclosed class", glob_match("[ab", "[ab"));
        t.assert_true("mismatch", !glob_match("main.cpp", "main.c"));
    });
    t.test("long input", [](testing & t) {
        const std::string path(100000, 'a');
        t.assert_true("long literal", glob_match(path, path));
        t.assert_true("long path", glob_match("**", path));
        t.assert_true("too many wildcards", !glob_match(std::string(1000, '*'), "a"));
    });
}

//
// OpenAI speech API
//

static void test_speech_convert(testing & t) {
    const json base = {{"model", "tts"}, {"input", "Hello"}, {"voice", "alba"}};

    auto with = [&](const char * key, const json & value) {
        json body = base;
        body[key] = value;
        return body;
    };
    auto rejected = [&](const char * key, const json & value) {
        try {
            convert_speech_to_tts(with(key, value));
        } catch (const std::invalid_argument &) {
            return true;
        }
        return false;
    };

    // defaults
    json out = convert_speech_to_tts(base);
    t.assert_equal("input kept",        std::string("Hello"), out.at("input").get<std::string>());
    t.assert_equal("voice kept",        std::string("alba"),  out.at("voice").get<std::string>());
    t.assert_equal("default format",    std::string("wav"),   out.at("response_format").get<std::string>());
    t.assert_true ("no stream",         !out.contains("stream"));

    // response_format
    out = convert_speech_to_tts(with("response_format", "wav"));
    t.assert_equal("wav",               std::string("wav"),   out.at("response_format").get<std::string>());
    out = convert_speech_to_tts(with("response_format", "pcm"));
    t.assert_equal("pcm is 16-bit",     std::string("pcm16"), out.at("response_format").get<std::string>());
    for (const char * format : {"mp3", "opus", "aac", "flac", "pcm16"}) {
        t.assert_true(std::string("rejects ") + format, rejected("response_format", format));
    }

    // custom voice
    out = convert_speech_to_tts(with("voice", json{{"id", "voice_1234"}}));
    t.assert_equal("voice object",      std::string("voice_1234"), out.at("voice").get<std::string>());

    // stream_format
    out = convert_speech_to_tts(with("stream_format", "audio"));
    t.assert_true ("audio streams",     out.at("stream").get<bool>());
    t.assert_true ("rejects sse",       rejected("stream_format", "sse"));

    // speed is forwarded, the model decides whether it is supported
    out = convert_speech_to_tts(with("speed", 1.5));
    t.assert_equal("speed forwarded",   1.5, out.at("speed").get<double>());

    // instructions are ignored
    t.assert_true ("instructions",      !rejected("instructions", "whisper"));
}

static void test_anthropic_text_content(testing & t) {
    auto convert = [](const char * role, const json & content) {
        return server_chat_convert_anthropic_to_oai({
            {"messages", json::array({{{"role", role}, {"content", content}}})}
        }).at("messages");
    };
    const json cache_control = {{"type", "ephemeral"}, {"ttl", "1h"}};

    t.test("single_text", [&](testing & t) {
        for (const char * role : {"system", "user", "assistant"}) {
            for (const char * text : {"# Environment\nKeep this prefix unchanged.", ""}) {
                json block = {{"type", "text"}, {"text", text}};
                const json expected = convert(role, text);
                t.assert_equal("plain block", expected.dump(), convert(role, json::array({block})).dump());
                block["cache_control"] = cache_control;
                t.assert_equal("cached block", expected.dump(), convert(role, json::array({block})).dump());
            }
        }
    });

    t.test("system_parameter", [&](testing & t) {
        json body = {{"system", "Environment"}, {"messages", json::array({{{"role", "user"}, {"content", "Hello"}}})}};
        const json expected = server_chat_convert_anthropic_to_oai(body);
        body["system"] = json::array({{{"type", "text"}, {"text", "Environment"}, {"cache_control", cache_control}}});
        t.assert_equal("system block", expected.dump(), server_chat_convert_anthropic_to_oai(body).dump());
    });

    t.test("multipart_text", [&](testing & t) {
        const json expected = json::array({
            {{"type", "text"}, {"text", "First"}},
            {{"type", "text"}, {"text", "Second"}}
        });
        json content = expected;
        content[0]["cache_control"] = cache_control;
        content[1]["cache_control"] = cache_control;
        const json messages = convert("user", content);
        t.assert_equal("parts preserved without metadata", expected.dump(), messages.at(0).at("content").dump());
    });

    t.test("image", [&](testing & t) {
        const json image = {{"type", "image"}, {"source", {{"type", "url"}, {"url", "https://example.com/image.png"}}}};
        const json expected_image = {{"type", "image_url"}, {"image_url", {{"url", "https://example.com/image.png"}}}};
        const json text = {{"type", "text"}, {"text", "Describe this"}};
        json cached_text = text;
        cached_text["cache_control"] = cache_control;
        const json messages = convert("user", json::array({cached_text, image}));
        t.assert_equal("text and image preserved", json::array({text, expected_image}).dump(), messages.at(0).at("content").dump());
        const json image_only = convert("user", json::array({image}));
        t.assert_equal("single image stays an array", json::array({expected_image}).dump(), image_only.at(0).at("content").dump());
    });

    t.test("thinking_and_tool_use", [&](testing & t) {
        const json messages = convert("assistant", json::array({
            {{"type", "thinking"}, {"thinking", "Check the weather"}},
            {{"type", "text"}, {"text", "Looking it up"}, {"cache_control", cache_control}},
            {{"type", "tool_use"}, {"id", "call_1"}, {"name", "weather"}, {"input", {{"city", "Chicago"}}}}
        }));
        const json expected = json::array({{
            {"role", "assistant"},
            {"content", "Looking it up"},
            {"reasoning_content", "Check the weather"},
            {"tool_calls", json::array({{
                {"id", "call_1"}, {"type", "function"},
                {"function", {{"name", "weather"}, {"arguments", "{\"city\":\"Chicago\"}"}}}
            }})}
        }});
        t.assert_equal("one assistant message", expected.size(), messages.size());
        for (const char * field : {"role", "content", "reasoning_content", "tool_calls"}) {
            t.assert_equal(field, expected.at(0).at(field).dump(), messages.at(0).at(field).dump());
        }
    });
}

static void test_pcm_f32_to_s16(testing & t) {
    auto sample = [](const std::string & bytes, size_t i) {
        int16_t v;
        memcpy(&v, bytes.data() + i * sizeof(v), sizeof(v));
        return (int) v;
    };

    const std::vector<float> samples = {0.0f, 1.0f, -1.0f, 0.5f, 2.0f, -2.0f};
    const std::string bytes = pcm_f32_to_s16(samples.data(), samples.size());
    t.assert_equal("size",           (size_t) 12, bytes.size());
    t.assert_equal("zero",           0,      sample(bytes, 0));
    t.assert_equal("max",            32767,  sample(bytes, 1));
    t.assert_equal("min",            -32767, sample(bytes, 2));
    t.assert_equal("rounds",         16384,  sample(bytes, 3));
    t.assert_equal("clamps above",   32767,  sample(bytes, 4));
    t.assert_equal("clamps below",   -32767, sample(bytes, 5));
    t.assert_true ("empty",          pcm_f32_to_s16(nullptr, 0).empty());
}

static void test_responses_tool_output_items(testing & t, stop_type stop, size_t expected_arguments_done) {
    server_task_result_cmpl_final result{};
    result.oaicompat_msg.role              = "assistant";
    result.oaicompat_msg.reasoning_content = "Choose the tools.";
    result.oaicompat_msg.content           = "Checking.";
    const char * clock_args = stop == STOP_TYPE_LIMIT_TOKEN ? "{\"zone\":" : "{}";
    result.oaicompat_msg.tool_calls = {
        {"weather", "{\"city\":\"Paris\"}", "weather_id"},
        {"clock",   clock_args,             "clock_id"},
    };
    result.stop = stop;

    const json events = result.to_json_oaicompat_resp_stream();
    const json & terminal = events.at(events.size() - 1);
    const char * terminal_type = stop == STOP_TYPE_LIMIT_TOKEN ? "response.incomplete" : "response.completed";
    t.assert_true("response ends last", terminal.at("event") == terminal_type);
    const json & output = terminal.at("data").at("response").at("output");

    size_t count = 0;
    size_t arguments_done = 0;
    for (size_t i = 0; i < events.size(); ++i) {
        const auto & event = events[i];
        if (event.at("event") == "response.function_call_arguments.done") {
            ++arguments_done;
        }
        if (event.at("event") != "response.output_item.done") {
            continue;
        }
        const json & data = event.at("data");
        const json & item = data.at("item");
        if (item.at("type") != "function_call") {
            continue;
        }
        const auto & call = result.oaicompat_msg.tool_calls.at(count);
        const size_t index = 2 + count; // Reasoning and text already occupy two output slots.
        // The index is in the whole response, not just the list of tool calls.
        t.assert_equal("index", index, data.at("output_index").get<size_t>());
        // Associate each call with its own item and argument payload, in call order.
        t.assert_true("item id", item.at("id") == "fc_" + call.id);
        t.assert_true("arguments", item.at("arguments") == call.arguments);
        // The event and terminal response must describe the same item at that index.
        t.assert_true("same final item", item == output.at(index));
        const bool call_completed = count < expected_arguments_done;
        t.assert_true("tool item status", item.at("status") == (call_completed ? "completed" : "incomplete"));
        const bool has_arguments_done = i > 0 && events.at(i - 1).at("event") == "response.function_call_arguments.done";
        if (call_completed && t.assert_true("arguments done before item done", has_arguments_done)) {
            const auto & args = events.at(i - 1).at("data");
            t.assert_true("arguments event type", args.at("type") == "response.function_call_arguments.done");
            t.assert_true("arguments item id", args.at("item_id") == item.at("id"));
            t.assert_true("arguments output index", args.at("output_index") == data.at("output_index"));
            t.assert_true("final arguments", args.at("arguments") == call.arguments);
        }
        ++count;
    }
    // A truncated call still has an output item, but no arguments.done event.
    t.assert_equal("one done event per tool call", result.oaicompat_msg.tool_calls.size(), count);
    t.assert_equal("one arguments done per completed call", expected_arguments_done, arguments_done);
}

static void test_responses_truncated_item_status(testing & t) {
    for (const std::string last_type : {"reasoning", "message", "function_call"}) {
        t.test(last_type, [&](testing & t) {
            server_task_result_cmpl_final result{};
            result.stop = STOP_TYPE_LIMIT_TOKEN;
            result.oaicompat_msg.role = "assistant";
            if (last_type == "reasoning" || last_type == "function_call") {
                result.oaicompat_msg.reasoning_content = "Thinking.";
            }
            if (last_type != "reasoning") {
                result.oaicompat_msg.content = "Checking.";
            }
            if (last_type == "function_call") {
                result.oaicompat_msg.tool_calls = {{"clock", "{\"zone\":", "clock_id"}};
            }

            const auto response = result.to_json_oaicompat_resp();
            const auto events = result.to_json_oaicompat_resp_stream();
            const auto & terminal = events.back();
            const auto & output = response.at("output");
            const auto & streamed = terminal.at("data").at("response").at("output");
            const std::vector<std::string> types = last_type == "function_call"
                ? std::vector<std::string>{"reasoning", "message", "function_call"}
                : std::vector<std::string>{last_type};
            t.assert_true("JSON incomplete", response.at("status") == "incomplete");
            t.assert_true("SSE incomplete", terminal.at("event") == "response.incomplete");
            t.assert_equal("JSON item count", types.size(), output.size());
            t.assert_equal("SSE item count", types.size(), streamed.size());
            for (size_t i = 0; i < types.size(); ++i) {
                const char * status = i + 1 == types.size() ? "incomplete" : "completed";
                t.assert_true("JSON item type", output.at(i).at("type") == types[i]);
                t.assert_true("SSE item type", streamed.at(i).at("type") == types[i]);
                t.assert_true("JSON item status", output.at(i).at("status") == status);
                t.assert_true("SSE item status", streamed.at(i).at("status") == status);
            }
        });
    }
}

static void test_responses_time_limit(testing & t) {
    server_task_result_cmpl_final result{};
    result.stop = STOP_TYPE_LIMIT_TIME;

    // Verify the wire mapping without depending on a real-time deadline during generation.
    const auto   response = result.to_json_oaicompat_resp();
    const auto   events   = result.to_json_oaicompat_resp_stream();
    const auto & terminal = events.back();
    const auto & streamed = terminal.at("data").at("response");
    t.assert_true("JSON incomplete", response.at("status") == "incomplete");
    t.assert_true("JSON time limit", response.at("incomplete_details").at("reason") == "time_limit");
    t.assert_true("SSE incomplete event", terminal.at("event") == "response.incomplete");
    t.assert_true("SSE matching status", streamed.at("status") == response.at("status"));
    t.assert_true("SSE matching reason", streamed.at("incomplete_details") == response.at("incomplete_details"));
}

static void test_server_lab_l34(testing & t) {
    auto set_env = [](const char * k, const char * v) {
#if defined(_WIN32)
        _putenv_s(k, v ? v : "");
#else
        if (v) {
            setenv(k, v, 1);
        } else {
            unsetenv(k);
        }
#endif
    };

    const char * env_keys[] = {
        "TOSH_LAB_L34_DISABLE",
        "TOSH_LAB_BUDGET_MS",
        "TOSH_LAB_PRIORITY",
        "TOSH_LAB_ISOLATE_SHORT",
        "TOSH_LAB_SHAPE_SNAP",
        "TOSH_LAB_SHORT_MAX",
        "TOSH_LAB_DEEP_CTX",
        "TOSH_MGPU_ONESHOT_F32",
        "TOSH_MGPU_ONESHOT_F16",
        "TOSH_MGPU_PEER_MIN_ELEMS",
        "TOSH_MGPU_PEER_MIN_BATCH",
    };

    struct env_guard {
        std::vector<std::pair<std::string, std::pair<bool, std::string>>> saved;
        ~env_guard() {
            for (const auto & item : saved) {
#if defined(_WIN32)
                _putenv_s(item.first.c_str(), item.second.first ? item.second.second.c_str() : "");
#else
                if (item.second.first) {
                    setenv(item.first.c_str(), item.second.second.c_str(), 1);
                } else {
                    unsetenv(item.first.c_str());
                }
#endif
            }
        }
    } guard;

    for (const char * k : env_keys) {
        const char * cur = std::getenv(k);
        guard.saved.push_back({k, {cur != nullptr, cur ? std::string(cur) : std::string()}});
        set_env(k, nullptr);
    }

    t.test("config defaults and reversible toggles", [&](testing & t) {
        const auto def = server_lab::config::from_env();
        t.assert_true("default inactive", !def.l34_active());
        t.assert_equal("default priority", (int32_t) 0, def.priority_mode);
        t.assert_true("default budget off", def.budget_ms == 0.0);
        t.assert_true("default isolate off", !def.isolate_short);
        t.assert_true("default shape_snap off", !def.shape_snap);

        set_env("TOSH_LAB_BUDGET_MS", "420");
        const auto l34 = server_lab::config::from_env();
        t.assert_true("budget enables l34", l34.l34_active());
        t.assert_true("budget value", std::abs(l34.budget_ms - 420.0) < 1e-9);
        t.assert_equal("auto priority 2", (int32_t) 2, l34.priority_mode);
        t.assert_true("auto isolate on", l34.isolate_short);
        t.assert_true("auto shape_snap on", l34.shape_snap);

        set_env("TOSH_LAB_ISOLATE_SHORT", "0");
        set_env("TOSH_LAB_SHAPE_SNAP", "0");
        set_env("TOSH_LAB_SHORT_MAX", "256");
        set_env("TOSH_LAB_DEEP_CTX", "2048");
        const auto ablate = server_lab::config::from_env();
        t.assert_true("ablate isolate off", !ablate.isolate_short);
        t.assert_true("ablate shape_snap off", !ablate.shape_snap);
        t.assert_equal("short_max override", (int32_t) 256, ablate.short_max_tokens);
        t.assert_equal("deep_ctx override", (int32_t) 2048, ablate.deep_ctx_tokens);

        set_env("TOSH_LAB_L34_DISABLE", "false");
        const auto not_killed = server_lab::config::from_env();
        t.assert_true("disable=false keeps l34 active", not_killed.l34_active());

        set_env("TOSH_LAB_ISOLATE_SHORT", "off");
        set_env("TOSH_LAB_SHAPE_SNAP", "NO");
        const auto word_falsy = server_lab::config::from_env();
        t.assert_true("off disables isolate", !word_falsy.isolate_short);
        t.assert_true("NO disables shape_snap", !word_falsy.shape_snap);

        set_env("TOSH_LAB_L34_DISABLE", "1");
        const auto killed = server_lab::config::from_env();
        t.assert_true("master disable kills l34", !killed.l34_active());
        t.assert_true("master disable clears budget", killed.budget_ms == 0.0);
        t.assert_equal("master disable clears priority 2", (int32_t) 0, killed.priority_mode);

        // Master L3+L4 disable still preserves explicit L2 TOSH_LAB_PRIORITY=1.
        set_env("TOSH_LAB_PRIORITY", "1");
        const auto l2_kept = server_lab::config::from_env();
        t.assert_equal("l2 priority preserved", (int32_t) 1, l2_kept.priority_mode);
        t.assert_true("l34 stays inactive", !l2_kept.l34_active());

        // Malformed/non-positive budget values stay disabled.
        for (const char * k : env_keys) {
            set_env(k, nullptr);
        }
        for (const char * bad : {"-10", "0", "nan", "inf", "abc", "450xyz"}) {
            set_env("TOSH_LAB_BUDGET_MS", bad);
            const auto bad_cfg = server_lab::config::from_env();
            t.assert_true(std::string("reject bad budget ") + bad, !bad_cfg.l34_active() && bad_cfg.budget_ms == 0.0);
        }
        set_env("TOSH_LAB_BUDGET_MS", nullptr);

        // Malformed integer overrides must NOT silently overwrite defaults (e.g. deep_ctx -> 0).
        set_env("TOSH_LAB_DEEP_CTX", "abc");
        set_env("TOSH_LAB_SHORT_MAX", "96xyz");
        set_env("TOSH_LAB_PRIORITY", "2x");
        const auto bad_ints = server_lab::config::from_env();
        t.assert_equal("reject bad deep_ctx", (int32_t) 1024, bad_ints.deep_ctx_tokens);
        t.assert_equal("reject bad short_max", (int32_t) 128, bad_ints.short_max_tokens);
        t.assert_equal("reject bad priority", (int32_t) 0, bad_ints.priority_mode);
        set_env("TOSH_LAB_DEEP_CTX", "0");
        t.assert_equal("accept explicit zero deep_ctx", (int32_t) 0, server_lab::config::from_env().deep_ctx_tokens);
        set_env("TOSH_LAB_DEEP_CTX", nullptr);
        set_env("TOSH_LAB_SHORT_MAX", nullptr);
        set_env("TOSH_LAB_PRIORITY", nullptr);
    });

    t.test("collective env precedence and ladder pruning", [&](testing & t) {
        server_lab::hardware_profile hw;
        hw.tp_width      = 4;
        hw.n_embd        = 3072;
        hw.hybrid_or_rec = true;
        hw.shape_snap    = true;

        server_lab::hardware_profile::apply_collective_env(hw, "nemochonk");
        t.assert_true("nemochonk default f32", hw.f32_oneshot);
        t.assert_equal("tp4 default elems", (int64_t) 327680, hw.peer_min_elems);
        t.assert_equal("nemochonk pmr", (int32_t) 107, hw.peer_min_rows());
        t.assert_true("nemochonk prunes 64", hw.build_ladder() == std::vector<int32_t>({32, 128, 192, 256, 384, 512}));

        set_env("TOSH_MGPU_ONESHOT_F32", "0");
        server_lab::hardware_profile::apply_collective_env(hw, "nemochonk");
        t.assert_true("f32=0 opt-out", !hw.f32_oneshot);
        t.assert_true("opt-out keeps 64", hw.build_ladder() == std::vector<int32_t>({32, 64, 128, 192, 256, 384, 512}));

        set_env("TOSH_MGPU_ONESHOT_F32", "1");
        set_env("TOSH_MGPU_ONESHOT_F16", "1");
        hw.n_embd = 2048;
        server_lab::hardware_profile::apply_collective_env(hw, "qwen4exp");
        t.assert_true("f32=1 beats f16=1", hw.f32_oneshot);
        t.assert_equal("qwen4 pmr", (int32_t) 160, hw.peer_min_rows());
        t.assert_true("qwen4 forced f32 prunes 64 and 128", hw.build_ladder() == std::vector<int32_t>({32, 192, 256, 384, 512}));

        set_env("TOSH_MGPU_ONESHOT_F32", nullptr);
        set_env("TOSH_MGPU_ONESHOT_F16", nullptr);
        hw.n_embd = 5120;
        server_lab::hardware_profile::apply_collective_env(hw, "qwen35");
        t.assert_true("qwen35 default auto-f16", !hw.f32_oneshot);
        t.assert_equal("qwen35 pmr", (int32_t) 64, hw.peer_min_rows());
        t.assert_true("qwen35 keeps 64", hw.build_ladder() == std::vector<int32_t>({32, 64, 128, 192, 256, 384, 512}));

        // Pure-attention vs hybrid vs sequential split_equal prompt_budget alignment.
        const auto q_ladder = hw.build_ladder();
        t.assert_equal("hybrid +1 peel at 64", (int32_t) 65, hw.prompt_budget(q_ladder, 64, 1, true));
        t.assert_equal("hybrid no +1 when non-unit", (int32_t) 64, hw.prompt_budget(q_ladder, 64, 4, false));

        // Hybrid with tight n_batch == n_ubatch steps down to avoid 510 partial tile.
        auto tight = hw;
        tight.n_batch  = 512;
        tight.n_ubatch = 512;
        const auto tight_plan = tight.plan_prompt_budget(q_ladder, 6, 1, true, false);
        t.assert_equal("tight hybrid steps down to 384", (int32_t) 384, tight_plan.target_rung);
        t.assert_equal("tight hybrid budget 385", (int32_t) 385, tight_plan.prompt_tokens);

        // Pure-attention unified KV (split_simple) vs non-unified KV (split_equal sequential).
        hw.hybrid_or_rec = false;
        t.assert_equal("attn total-align 512", (int32_t) 511, hw.prompt_budget(q_ladder, 512, 1, true));
        t.assert_equal("attn total-align 128", (int32_t) 125, hw.prompt_budget(q_ladder, 128, 3, true));
        const auto snap = hw.plan_prompt_budget(q_ladder, 0, 32, true, false);
        t.assert_equal("attn snap up prompt", (int32_t) 32, snap.prompt_tokens);
        t.assert_equal("attn snap up rung_idx", (size_t) 1, snap.rung_idx);
        t.assert_equal("attn snap up rung", (int32_t) 64, snap.target_rung);
        t.assert_equal("zero room guard", (int32_t) 0, hw.prompt_budget(q_ladder, 128, 1024, true));

        hw.kv_unified = false;
        t.assert_true("non-kvu uses split_equal sequential",
                hw.effective_split_kind() == server_lab::hardware_profile::split_kind::equal_sequential);
        t.assert_equal("non-kvu seq peel true -> 129", (int32_t) 129,
                hw.plan_prompt_budget(q_ladder, 2, 2, true, true).prompt_tokens);
        t.assert_equal("non-kvu seq peel false -> 128", (int32_t) 128,
                hw.plan_prompt_budget(q_ladder, 2, 2, true, false).prompt_tokens);
    });

    t.test("bounded continuation fairness and cancellation", [&](testing & t) {
        struct slot_stub {
            int id;
            bool eligible;
            int done;
            int total;
        };
        server_lab::turns turns;
        auto step_order = [&](std::vector<slot_stub> & s) {
            return turns.order_bounded(
                s,
                [](const slot_stub & x) { return x.eligible; },
                [](const slot_stub & x) { return x.done < x.total; },
                [](const slot_stub & x) { return x.done > 0 && x.done < x.total && x.total <= 128; },
                [](const slot_stub & x) { return x.done == 0 && x.total <= 128; });
        };

        std::vector<slot_stub> s = {{0, true, 64, 64}, {1, true, 128, 2048}, {2, true, 64, 96}, {3, true, 0, 64}};
        t.assert_true("continuing short promoted", step_order(s));
        t.assert_equal("slot 2 first", 2, s[1].id);
        t.assert_true("owed set", turns.owed);

        // Cancelling promotion clears owed cleanly.
        turns.cancel_promotion();
        t.assert_true("owed cleared", !turns.owed);

        // 100-turn flood of fresh shorts preserves strict 50% floor for oldest background prompt.
        int bg_turns = 0;
        for (int k = 0; k < 100; ++k) {
            std::vector<slot_stub> flood = {{0, true, 10, 10}, {1, true, 64, 8192}, {10 + k, true, 0, 64}};
            step_order(flood);
            if (flood[1].id == 1) {
                ++bg_turns;
            }
        }
        t.assert_equal("strict 50% bg fairness", 50, bg_turns);
    });

    t.test("step controller convergence, drift, reset, and filters", [&](testing & t) {
        server_lab::hardware_profile nemo;
        nemo.n_embd         = 3072;
        nemo.tp_width       = 4;
        nemo.peer_min_elems = 327680;
        nemo.f32_oneshot    = true;
        nemo.hybrid_or_rec  = true;

        server_lab::step_controller ctrl;
        ctrl.init(nemo, 450.0);
        t.assert_equal("initial rung 128", (int32_t) 128, ctrl.current_rung());

        auto mk = [&](int32_t n_prompt, int32_t pos, bool isolated) {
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

        // Async unsynced step and its immediately following drain step must be filtered out.
        t.assert_true("unsynced not observed", !ctrl.observe_step(mk(128, 0, false), false, 1.5));
        t.assert_true("unsynced latched", ctrl.had_unsynced_prev);
        t.assert_true("drain not observed", !ctrl.observe_step(mk(128, 128, false), true, 950.0));
        t.assert_true("unsynced cleared", !ctrl.had_unsynced_prev);
        t.assert_equal("rung unchanged on drain", (int32_t) 128, ctrl.current_rung());

        // Isolated short turn and tiny prompt tail do not pollute EWMA or last_prompt_pos.
        t.assert_true("isolated observed cleanly", ctrl.observe_step(mk(64, 0, true), true, 120.0));
        t.assert_true("tail observed cleanly", ctrl.observe_step(mk(12, 4999, false), true, 40.0));
        t.assert_true("ewma still unseen", ctrl.rung_ms[ctrl.rung_idx] == 0.0);
        t.assert_equal("tail did not touch last_prompt_pos", (int32_t) -1, ctrl.last_prompt_pos);

        // Ramp 128 -> 192 -> 256 and stabilize at 256.
        for (int i = 0; i < 3; ++i) {
            ctrl.observe_step(mk(128, i * 128, false), true, 290.0);
        }
        t.assert_equal("climbed to 192", (int32_t) 192, ctrl.current_rung());
        for (int i = 0; i < 3; ++i) {
            ctrl.observe_step(mk(192, 512 + i * 192, false), true, 350.0);
        }
        t.assert_equal("climbed to 256", (int32_t) 256, ctrl.current_rung());
        for (int i = 0; i < 8; ++i) {
            ctrl.observe_step(mk(256, 2048 + i * 256, false), true, 415.0);
        }
        t.assert_equal("locked at 256", (int32_t) 256, ctrl.current_rung());

        // Depth drift pushes 256 -> 192; stale pos=896 EMA on 192 re-seeds at 96K -> immediate drop to 128.
        ctrl.observe_step(mk(256, 96000, false), true, 520.0);
        t.assert_equal("dropped to 192", (int32_t) 192, ctrl.current_rung());
        ctrl.observe_step(mk(192, 96256, false), true, 470.0);
        t.assert_equal("stale ema re-seeded drop to 128", (int32_t) 128, ctrl.current_rung());
        ctrl.observe_step(mk(128, 96512, false), true, 860.0);
        t.assert_equal("emergency drop to 32", (int32_t) 32, ctrl.current_rung());
        ctrl.observe_step(mk(32, 0, false), true, 180.0);
        t.assert_true("depth reset clears all rungs", ctrl.rung_ms[1] == 0.0 && ctrl.rung_ms[2] == 0.0);
        for (int i = 1; i < 3; ++i) {
            ctrl.observe_step(mk(32, i * 32, false), true, 180.0);
        }
        t.assert_equal("depth reset recovers 128", (int32_t) 128, ctrl.current_rung());

        // High decode concurrency on pure-attention split_simple: expected_prompt=12 (< 32/2=16) still climbs.
        server_lab::hardware_profile attn;
        attn.hybrid_or_rec = false;
        server_lab::step_controller attn_ctrl;
        attn_ctrl.init(attn, 450.0);
        attn_ctrl.rung_idx = 0; // rung 32
        for (int i = 0; i < 3; ++i) {
            const auto plan = attn_ctrl.plan_prompt_budget(20, true, false);
            t.assert_equal("high decode expected prompt", (int32_t) 12, plan.prompt_tokens);
            server_lab::step_controller::pending_step st;
            st.active          = true;
            st.rung_idx        = plan.rung_idx;
            st.target_rung     = plan.target_rung;
            st.expected_prompt = plan.prompt_tokens;
            st.n_decode        = 20;
            st.n_prompt        = 12;
            st.prompt_pos      = i * 12;
            attn_ctrl.observe_step(st, true, 90.0);
        }
        t.assert_equal("high decode climbs to 64", (int32_t) 64, attn_ctrl.current_rung());
    });

    t.test("sequential peel lookahead skips ineligible slots", [&](testing & t) {
        struct fake_slot {
            int32_t id;
            bool    eligible_prompt;
        };
        const std::vector<fake_slot> gen = { {0, false}, {1, false} };
        auto is_elig = [](const fake_slot & s) { return s.eligible_prompt; };
        auto get_id  = [](const fake_slot & s) { return s.id; };

        // Ineligible slot 2 (e.g., TTS/REALTIME/WAIT_OTHER/incompatible) before eligible slot 3 -> false.
        const std::vector<fake_slot> f1 = { {0, false}, {1, false}, {2, false}, {3, true} };
        t.assert_true("ineligible id=2 skipped, eligible id=3 has no peel",
                      !server_lab::has_sequential_peel(f1, gen, is_elig, get_id));

        // Ineligible slot 3 before eligible slot 2 -> true (gen id=1 + 1 == 2).
        const std::vector<fake_slot> f2 = { {0, false}, {1, false}, {3, false}, {2, true} };
        t.assert_true("ineligible id=3 skipped, eligible id=2 peels",
                      server_lab::has_sequential_peel(f2, gen, is_elig, get_id));

        // No eligible prompt slots -> false.
        const std::vector<fake_slot> f3 = { {0, false}, {2, false} };
        t.assert_true("no eligible prompt -> false",
                      !server_lab::has_sequential_peel(f3, gen, is_elig, get_id));

        // Generating id=2, eligible prompt id=0 -> false.
        const std::vector<fake_slot> gen2 = { {2, false} };
        const std::vector<fake_slot> f4   = { {0, true}, {2, false} };
        t.assert_true("prompt id=0 before gen id=2 -> false",
                      !server_lab::has_sequential_peel(f4, gen2, is_elig, get_id));
    });
}

static void test_server_state_envelope_s1(testing & t) {
    using namespace bellows_state;

    auto make_fixture = []() {
        expected_target tgt;
        tgt.checkpoint_sha256        = sha256_bytes("ckpt-nemochonk-v1", 17);
        tgt.tokenizer_sha256         = sha256_bytes("tok-nemochonk-v1", 16);
        tgt.geometry.arch            = "nemochonk";
        tgt.geometry.backend_kind    = "metal";
        tgt.geometry.n_layer         = 40;
        tgt.geometry.n_embd          = 3072;
        tgt.geometry.n_head          = 24;
        tgt.geometry.n_head_kv       = 4;
        tgt.geometry.n_embd_k_gqa    = 512;
        tgt.geometry.n_embd_v_gqa    = 512;
        tgt.geometry.n_ctx_train     = 131072;
        tgt.geometry.n_ctx_slot      = 16384;
        tgt.geometry.type_k          = 1;
        tgt.geometry.type_v          = 1;
        tgt.geometry.n_swa           = 0;
        tgt.geometry.n_state_cells   = 5;
        tgt.geometry.source_tp_width = 4;
        tgt.geometry.state_flags     = LLAMA_STATE_SEQ_FLAGS_NONE;
        tgt.is_recurrent             = false;
        tgt.is_hybrid                = true;
        tgt.kv_unified               = true;
        tgt.has_draft                = false;
        tgt.n_vocab                  = 131072;

        envelope env;
        env.tokens               = { 10, 20, 30, 40, 50 };
        env.target_state         = { 0xde, 0xad, 0xbe, 0xef, 0x01, 0x02, 0x03, 0x04 };
        env.header.version       = ENVELOPE_VERSION;
        env.header.flags         = FLAG_HAS_Y0 | FLAG_HYBRID | FLAG_KV_UNIFIED;
        env.header.checkpoint_sha256 = tgt.checkpoint_sha256;
        env.header.tokenizer_sha256  = tgt.tokenizer_sha256;
        env.header.geometry          = tgt.geometry;
        env.header.receipt.session_id       = 77;
        env.header.receipt.branch_id        = 1;
        env.header.receipt.n_prompt_tokens  = 4;
        env.header.receipt.n_decoded_tokens = 2; // 1 decoded token in KV (50) + pending y0 (60)
        env.header.receipt.pos_next         = 5;
        env.header.receipt.y0               = 60;
        env.header.receipt.stop_reason      = (uint32_t) stop_reason_code::none;
        env.header.receipt.rng_seed         = 20261227u;
        env.header.receipt.rng_step         = 2;
        env.header.receipt.sampler_config_sha256 = sha256_bytes("temp=0.7,top_k=40", 17);
        return std::make_pair(tgt, env);
    };

    t.test("sha256 NIST known answers and token digest", [&](testing & t) {
        t.assert_equal("empty sha256",
            std::string("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
            digest_to_hex(sha256_bytes("", 0)));
        t.assert_equal("abc sha256",
            std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
            digest_to_hex(sha256_bytes("abc", 3)));
        const std::string two_blk = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        t.assert_equal("two-block sha256",
            std::string("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"),
            digest_to_hex(sha256_bytes(two_blk.data(), two_blk.size())));

        sha256_digest parsed{};
        t.assert_true("digest_from_hex valid",
            digest_from_hex("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", parsed));
        t.assert_equal("digest_from_hex roundtrip",
            std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
            digest_to_hex(parsed));
        t.assert_true("digest_from_hex rejects short", !digest_from_hex("abcd", parsed));
        t.assert_true("digest_from_hex rejects non-hex", !digest_from_hex(std::string(64, 'z'), parsed));

        const std::vector<llama_token> toks = { 10, 20, 30, 40 };
        const auto d1 = compute_token_digest(toks, 4);
        const auto d2 = compute_token_digest(toks, 3);
        t.assert_true("prompt token digest sensitive to length", d1 != d2);
    });

    t.test("canonical binary roundtrip and fail-closed corruption checks", [&](testing & t) {
        auto [tgt, env] = make_fixture();
        std::vector<uint8_t> bytes;
        std::string err;
        t.assert_true("serialize ok", serialize(env, bytes, err));
        t.assert_true("starts with BLLWST01", bytes.size() > 8 && std::memcmp(bytes.data(), "BLLWST01", 8) == 0);

        envelope dec;
        t.assert_true("deserialize ok", deserialize(bytes, dec, err));
        t.assert_true("tokens match", dec.tokens == env.tokens);
        t.assert_true("target_state match", dec.target_state == env.target_state);
        t.assert_equal("receipt y0", (int32_t) 60, dec.header.receipt.y0);
        t.assert_equal("receipt rng_step", (uint64_t) 2, dec.header.receipt.rng_step);

        restore_policy pol;
        pol.has_expected_prompt_digest = true;
        pol.expected_prompt_digest     = env.header.prompt_token_digest;
        pol.has_expected_rng_seed      = true;
        pol.expected_rng_seed          = 20261227u;
        pol.has_expected_sampler_config = true;
        pol.expected_sampler_config    = env.header.receipt.sampler_config_sha256;
        t.assert_true("validate exact target ok", validate_envelope(dec, tgt, pol, err));

        // Cross-TP width allowed by default (ggml_backend_meta gathers/scatters unsharded KV).
        expected_target tp2_tgt = tgt;
        tp2_tgt.geometry.source_tp_width = 2;
        t.assert_true("cross-TP allowed by default", validate_envelope(dec, tp2_tgt, pol, err));
        restore_policy strict_tp = pol;
        strict_tp.require_same_tp_width = true;
        t.assert_true("cross-TP rejected when strict", !validate_envelope(dec, tp2_tgt, strict_tp, err));

        // Bad magic
        auto bad = bytes;
        bad[0] = 'X';
        t.assert_true("bad magic rejected", !deserialize(bad, dec, err));

        // Bad version
        bad = bytes;
        bad[8] = 2;
        t.assert_true("unsupported version rejected", !deserialize(bad, dec, err));

        // Unknown flag bit
        bad = bytes;
        bad[15] = 0x80;
        t.assert_true("unknown flags rejected", !deserialize(bad, dec, err));

        // Truncated buffer
        for (size_t cut : { (size_t) 0, (size_t) 7, (size_t) 64, bytes.size() - 1 }) {
            t.assert_true("truncated rejected", !deserialize(bytes.data(), cut, dec, err));
        }

        // Trailing garbage byte
        bad = bytes;
        bad.push_back(0x00);
        t.assert_true("trailing byte rejected", !deserialize(bad, dec, err));

        // Flipped payload byte caught by payload_sha256
        bad = bytes;
        bad[bad.size() - 3] ^= 0x01;
        t.assert_true("flipped payload byte rejected", !deserialize(bad, dec, err));
    });

    t.test("fail-closed validation matrix", [&](testing & t) {
        auto [tgt, env] = make_fixture();
        std::vector<uint8_t> bytes;
        std::string err;
        t.assert_true("serialize", serialize(env, bytes, err));

        restore_policy pol;

        // Checkpoint hash mismatch
        {
            expected_target bad_tgt = tgt;
            bad_tgt.checkpoint_sha256[0] ^= 0xff;
            t.assert_true("checkpoint mismatch rejected", !validate_envelope(env, bad_tgt, pol, err));
        }
        // Tokenizer hash mismatch
        {
            expected_target bad_tgt = tgt;
            bad_tgt.tokenizer_sha256[31] ^= 0xff;
            t.assert_true("tokenizer mismatch rejected", !validate_envelope(env, bad_tgt, pol, err));
        }
        // Geometry mismatch (n_layer, type_k, n_swa, arch)
        {
            expected_target bad_tgt = tgt;
            bad_tgt.geometry.n_layer = 32;
            t.assert_true("n_layer mismatch rejected", !validate_envelope(env, bad_tgt, pol, err));
            bad_tgt = tgt;
            bad_tgt.geometry.type_k = 8; // Q8_0 vs F16
            t.assert_true("type_k mismatch rejected", !validate_envelope(env, bad_tgt, pol, err));
            bad_tgt = tgt;
            bad_tgt.geometry.n_swa = 4096;
            t.assert_true("n_swa mismatch rejected", !validate_envelope(env, bad_tgt, pol, err));
            bad_tgt = tgt;
            bad_tgt.geometry.n_rs_seq = 5;
            t.assert_true("n_rs_seq mismatch rejected on hybrid", !validate_envelope(env, bad_tgt, pol, err));
            bad_tgt = tgt;
            bad_tgt.geometry.arch = "qwen35moe";
            t.assert_true("arch mismatch rejected", !validate_envelope(env, bad_tgt, pol, err));
        }
        // Memory family mismatch
        {
            expected_target bad_tgt = tgt;
            bad_tgt.is_hybrid = false;
            t.assert_true("hybrid mismatch rejected", !validate_envelope(env, bad_tgt, pol, err));
        }
        // Slot capacity overflow
        {
            expected_target small_tgt = tgt;
            small_tgt.geometry.n_ctx_slot = 4;
            t.assert_true("slot overflow rejected", !validate_envelope(env, small_tgt, pol, err));
        }
        // Backend mismatch under default same-backend policy
        {
            expected_target cpu_tgt = tgt;
            cpu_tgt.geometry.backend_kind = "cpu";
            t.assert_true("different backend rejected by default", !validate_envelope(env, cpu_tgt, pol, err));
            restore_policy cross_be = pol;
            cross_be.require_same_backend = false;
            t.assert_true("different backend allowed if opted in", validate_envelope(env, cpu_tgt, cross_be, err));
        }
        // Compact / partial rejected by default
        {
            envelope compact_env = env;
            compact_env.header.flags |= FLAG_COMPACT;
            compact_env.header.geometry.state_flags |= LLAMA_STATE_SEQ_FLAGS_COMPACT;
            t.assert_true("compact rejected by default", !validate_envelope(compact_env, tgt, pol, err));
            restore_policy allow_c = pol;
            allow_c.allow_compact = true;
            t.assert_true("compact allowed when policy opts in", validate_envelope(compact_env, tgt, allow_c, err));
        }
        // Caller prompt_token_digest mismatch
        {
            restore_policy bad_pd = pol;
            bad_pd.has_expected_prompt_digest = true;
            bad_pd.expected_prompt_digest = sha256_bytes("wrong-prompt", 12);
            t.assert_true("prompt_token_digest mismatch rejected", !validate_envelope(env, tgt, bad_pd, err));
        }
        // Draft present without destination draft context
        {
            envelope dft_env = env;
            dft_env.header.flags |= FLAG_HAS_DRAFT;
            dft_env.draft_state = { 1, 2, 3, 4 };
            std::vector<uint8_t> dft_bytes;
            t.assert_true("serialize draft env", serialize(dft_env, dft_bytes, err));
            t.assert_true("draft rejected when destination has no draft", !validate_envelope(dft_env, tgt, pol, err));
            expected_target dft_tgt = tgt;
            dft_tgt.has_draft = true;
            t.assert_true("draft accepted when destination has draft", validate_envelope(dft_env, dft_tgt, pol, err));
        }
        // Spec state present without draft or destination draft context
        {
            envelope spec_env = env;
            spec_env.header.flags |= FLAG_HAS_SPEC;
            spec_env.spec_state = { 9, 8, 7, 6 };
            std::vector<uint8_t> spec_bytes;
            t.assert_true("serialize spec-only env", serialize(spec_env, spec_bytes, err));
            t.assert_true("spec-only rejected when destination has no draft and allow_drop_draft=false",
                !validate_envelope(spec_env, tgt, pol, err));
            restore_policy drop_pol = pol;
            drop_pol.allow_drop_draft = true;
            t.assert_true("spec-only allowed when allow_drop_draft=true",
                validate_envelope(spec_env, tgt, drop_pol, err));
        }
        // Invalid receipt invariants (y0 without count match, finished without stop_reason)
        {
            envelope bad_r = env;
            bad_r.header.receipt.n_decoded_tokens = 1; // expects 2 with HAS_Y0
            t.assert_true("bad n_decoded_tokens rejected", !validate_self_consistent(bad_r, err));

            bad_r = env;
            bad_r.header.flags |= FLAG_FINISHED;
            t.assert_true("finished without stop_reason rejected", !validate_self_consistent(bad_r, err));
            bad_r.header.receipt.stop_reason = (uint32_t) stop_reason_code::eos;
            t.assert_true("finished with eos stop_reason accepted", validate_self_consistent(bad_r, err));
        }
    });

    t.test("branching lineage and bounded RAM store eviction", [&](testing & t) {
        auto [tgt, env] = make_fixture();
        std::vector<uint8_t> parent_bytes;
        std::string err;
        t.assert_true("serialize parent", serialize(env, parent_bytes, err));

        envelope branch;
        t.assert_true("make_branch_envelope", make_branch_envelope(env, parent_bytes, 42, branch, err));
        t.assert_equal("branch_id updated", (uint64_t) 42, branch.header.receipt.branch_id);
        t.assert_equal("parent_envelope_sha256 matches parent bytes",
            digest_to_hex(sha256_bytes(parent_bytes.data(), parent_bytes.size())),
            digest_to_hex(branch.header.parent_envelope_sha256));

        std::vector<uint8_t> branch_bytes;
        t.assert_true("serialize branch", serialize(branch, branch_bytes, err));

        ram_envelope_store store;
        store.max_bytes = parent_bytes.size() + branch_bytes.size() - 1; // fits only 1 at a time
        sha256_digest s1{}, s2{};
        t.assert_true("put parent", store.put("env-a", parent_bytes, s1, err));
        t.assert_equal("count=1", (size_t) 1, store.count());
        t.assert_true("put branch evicts LRU", store.put("env-b", branch_bytes, s2, err));
        t.assert_equal("count=1 after eviction", (size_t) 1, store.count());
        t.assert_true("env-a evicted", store.get("env-a") == nullptr);
        t.assert_true("env-b present", store.get("env-b") != nullptr);

        store.max_bytes = 8; // too small
        t.assert_true("oversized put rejected", !store.put("env-c", branch_bytes, s2, err));
    });

    t.test("deterministic dist sampler RNG alignment across suspend/resume", [&](testing & t) {
        const uint32_t seed = 133742u;
        llama_sampler * continuous = llama_sampler_init_dist(seed);
        std::vector<llama_token> ref_seq;

        auto sample_one = [](llama_sampler * s, int step) -> llama_token {
            std::vector<llama_token_data> cands(16);
            for (int i = 0; i < 16; ++i) {
                const float logit = 0.25f * (float) ((i * 7 + step * 3) % 11) - 1.0f;
                cands[i] = { (llama_token) i, logit, 0.0f };
            }
            llama_token_data_array arr = { cands.data(), cands.size(), -1, false };
            llama_sampler_apply(s, &arr);
            return cands[(size_t) arr.selected].id;
        };

        for (int step = 0; step < 12; ++step) {
            ref_seq.push_back(sample_one(continuous, step));
        }

        // Simulate suspend after 5 draws (y0..y4), then fresh sampler aligned to rng_step = 5.
        llama_sampler * resumed = llama_sampler_init_dist(seed);
        std::string err;
        t.assert_true("wrong seed rejected", !align_dist_sampler_rng(resumed, seed + 1, 5, err));
        t.assert_true("align to rng_step=5 ok", align_dist_sampler_rng(resumed, seed, 5, err));

        for (int step = 5; step < 12; ++step) {
            const llama_token got = sample_one(resumed, step);
            t.assert_equal("resumed token matches continuous", ref_seq[(size_t) step], got);
        }

        llama_sampler_free(continuous);
        llama_sampler_free(resumed);

        // Full sampler chain (temp + top_k + top_p + dist) must align only the dist leaf.
        auto make_chain = []() {
            auto sparams = llama_sampler_chain_default_params();
            llama_sampler * chain = llama_sampler_chain_init(sparams);
            llama_sampler_chain_add(chain, llama_sampler_init_top_k(8));
            llama_sampler_chain_add(chain, llama_sampler_init_top_p(0.95f, 1));
            llama_sampler_chain_add(chain, llama_sampler_init_temp(0.8f));
            llama_sampler_chain_add(chain, llama_sampler_init_dist(seed));
            return chain;
        };
        llama_sampler * cont_chain = make_chain();
        std::vector<llama_token> chain_ref;
        for (int step = 0; step < 10; ++step) {
            chain_ref.push_back(sample_one(cont_chain, step));
        }
        llama_sampler * res_chain = make_chain();
        t.assert_true("chain huge rng_step rejected", !align_dist_sampler_rng(res_chain, seed, (uint64_t) MAX_TOKENS_CAP + 1, err));
        t.assert_true("chain align to step=4 ok", align_dist_sampler_rng(res_chain, seed, 4, err));
        for (int step = 4; step < 10; ++step) {
            t.assert_equal("resumed chain matches continuous", chain_ref[(size_t) step], sample_one(res_chain, step));
        }
        llama_sampler_free(cont_chain);
        llama_sampler_free(res_chain);

        // Greedy chain (no dist leaf) must fail closed.
        llama_sampler * greedy_chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(greedy_chain, llama_sampler_init_greedy());
        t.assert_true("greedy chain rejected for RNG align", !align_dist_sampler_rng(greedy_chain, LLAMA_DEFAULT_SEED, 3, err));
        llama_sampler_free(greedy_chain);
    });

    t.test("adversarial S1 state_flags, huge lengths, and RAM store overflow safety", [&](testing & t) {
        auto [tgt, env] = make_fixture();
        std::string err;

        // ON_DEVICE and unknown state_flags must fail closed on both serialize and deserialize.
        {
            envelope bad = env;
            bad.header.geometry.state_flags = LLAMA_STATE_SEQ_FLAGS_ON_DEVICE;
            t.assert_true("ON_DEVICE state_flags rejected", !validate_self_consistent(bad, err));
            bad.header.geometry.state_flags = 0x80000000u;
            t.assert_true("unknown state_flags bits rejected", !validate_self_consistent(bad, err));
        }

        // Non-ASCII arch rejected on serialize/validate.
        {
            envelope bad = env;
            bad.header.geometry.arch = "nemo\xff";
            t.assert_true("non-ASCII arch rejected", !validate_self_consistent(bad, err));
        }

        // Crafted wire buffer with huge n_tokens (u64::MAX) and matching payload_sha256 fails closed without OOM.
        {
            std::vector<uint8_t> raw;
            t.assert_true("serialize base", serialize(env, raw, err));
            // Locate payload start: rebuild a synthetic payload starting with n_tokens = UINT64_MAX.
            const size_t payload_sz = detail::payload_encoded_size(env);
            const size_t header_sz  = raw.size() - payload_sz;
            std::vector<uint8_t> crafted(raw.begin(), raw.begin() + (ptrdiff_t) header_sz);
            std::vector<uint8_t> fake_payload(40, 0xff); // n_tokens = UINT64_MAX, plus blob headers
            const sha256_digest fake_sha = sha256_bytes(fake_payload.data(), fake_payload.size());
            std::memcpy(crafted.data() + header_sz - 32, fake_sha.data(), 32);
            crafted.insert(crafted.end(), fake_payload.begin(), fake_payload.end());
            envelope out;
            t.assert_true("u64::MAX n_tokens rejected safely", !deserialize(crafted, out, err));

            // Crafted valid n_tokens=0 followed by target_state blob len = UINT64_MAX.
            std::vector<uint8_t> fake_payload2(16, 0x00);
            for (size_t i = 8; i < 16; ++i) fake_payload2[i] = 0xff;
            std::vector<uint8_t> crafted2(raw.begin(), raw.begin() + (ptrdiff_t) header_sz);
            const sha256_digest fake_sha2 = sha256_bytes(fake_payload2.data(), fake_payload2.size());
            std::memcpy(crafted2.data() + header_sz - 32, fake_sha2.data(), 32);
            crafted2.insert(crafted2.end(), fake_payload2.begin(), fake_payload2.end());
            t.assert_true("u64::MAX blob len rejected safely", !deserialize(crafted2, out, err));
        }

        // RAM store overflow safety with max_bytes = SIZE_MAX and non-printable id rejection.
        {
            ram_envelope_store store;
            store.max_bytes = std::numeric_limits<size_t>::max();
            sha256_digest sha{};
            t.assert_true("non-printable RAM id rejected", !store.put("bad\nid", { 1, 2, 3 }, sha, err));
            t.assert_true("SIZE_MAX budget put ok", store.put("ok-id", { 1, 2, 3, 4 }, sha, err));
            t.assert_equal("used_bytes=4", (size_t) 4, store.used_bytes);
        }
    });
}

static void test_c15_trace_schema(testing & t) {
    common_params base;
    const std::vector<llama_logit_bias> logit_bias_eog;

    t.test("valid trace_stage, trace_session, trace_request and null defaults", [&](testing & t) {
        const json ok = {
            { "trace_stage",   "code_edit" },
            { "trace_session", 200 },
            { "trace_request", 42 },
        };
        const task_params p = server_schema::eval_llama_cmpl_schema(nullptr, base, logit_bias_eog, ok);
        t.assert_equal("trace_stage parsed", std::string("code_edit"), p.trace_stage);
        t.assert_equal("trace_session parsed", (int64_t) 200, p.trace_session);
        t.assert_equal("trace_request parsed", (int64_t) 42, p.trace_request);

        const json nulls = {
            { "trace_stage",   nullptr },
            { "trace_session", nullptr },
            { "trace_request", nullptr },
        };
        const task_params pn = server_schema::eval_llama_cmpl_schema(nullptr, base, logit_bias_eog, nulls);
        t.assert_equal("null trace_stage defaults empty", std::string(""), pn.trace_stage);
        t.assert_equal("null trace_session defaults -1", (int64_t) -1, pn.trace_session);
        t.assert_equal("null trace_request defaults -1", (int64_t) -1, pn.trace_request);
    });

    t.test("reject invalid types and out-of-range ids", [&](testing & t) {
        auto expect_throw = [&](const char * label, const json & bad) {
            bool threw = false;
            try {
                (void) server_schema::eval_llama_cmpl_schema(nullptr, base, logit_bias_eog, bad);
            } catch (const std::invalid_argument &) {
                threw = true;
            }
            t.assert_true(label, threw);
        };
        expect_throw("numeric trace_stage rejected", json{{ "trace_stage", 123 }});
        expect_throw("array trace_stage rejected",   json{{ "trace_stage", json::array({"a"}) }});
        expect_throw("trace_session < -1 rejected",  json{{ "trace_session", -2 }});
        expect_throw("trace_request < -1 rejected",  json{{ "trace_request", -2 }});
        expect_throw("string trace_request rejected", json{{ "trace_request", "abc" }});
    });
}

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }

    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    t.test("server_tokens",                   test_server_tokens);
    t.test("utf8",                            test_utf8);
    t.test("sse",                             test_sse);
    t.test("json_helpers",                    test_json_helpers);
    t.test("lora_helpers",                    test_lora_helpers);
    t.test("server_prompt_reuse",             test_server_prompt_reuse);
    t.test("server_pipe",                     test_server_pipe);
    t.test("server_response_terminate",       test_server_response_terminate);
    t.test("decision_escape",                 test_decision_escape);
    t.test("rerank_template",                 test_rerank_template);
    t.test("decision_class_scores",           test_decision_class_scores);
    t.test("decision_ocr_jev_validation",     test_decision_ocr_jev_validation);
    t.test("decision_media_fields",           test_decision_media_fields);
    t.test("decision_d1_number_range",        test_decision_d1_number_range);
    t.test("decision_d1_split_sets",          test_decision_d1_split_sets);
    t.test("decision_depth",                  test_decision_depth);
    t.test("decision_media_order",            test_decision_media_order);
    t.test("glob_match",                      test_glob_match);
    t.test("dry_sequence_breakers",           test_dry_sequence_breakers);
    t.test("stop_strings",                    test_stop_strings);
    t.test("speech_convert",                  test_speech_convert);
    t.test("anthropic_text_content",          test_anthropic_text_content);
    t.test("pcm_f32_to_s16",                  test_pcm_f32_to_s16);
    t.test("responses_tool_output_items",     [](testing & t) { test_responses_tool_output_items(t, STOP_TYPE_EOS, 2); });
    t.test("responses_truncated_tool",        [](testing & t) { test_responses_tool_output_items(t, STOP_TYPE_LIMIT_TOKEN, 1); });
    t.test("responses_truncated_item_status", test_responses_truncated_item_status);
    t.test("responses_time_limit",            test_responses_time_limit);
    t.test("server_lab_l34",                  test_server_lab_l34);
    t.test("server_state_envelope_s1",        test_server_state_envelope_s1);
    t.test("c15_trace_schema",                test_c15_trace_schema);

    return t.summary();
}
