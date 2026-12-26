import asyncio
import unittest
from unittest.mock import patch

from test_video_api import agent  # also skips these tests when the agent's packages are missing


def chat_of(turns: int, size: int) -> list:
    """A chat of `turns` answered turns and one new question; every message has its own text."""
    msgs = []
    for i in range(turns):
        msgs += [{"role": "user", "content": f"q{i} ".ljust(size, "x")}, {"role": "assistant", "content": f"a{i} ".ljust(size, "x")}]
    return msgs + [{"role": "user", "content": f"q{turns} ".ljust(size, "x")}]


class HistoryWindowTests(unittest.TestCase):
    def test_the_start_moves_only_now_and_then_and_the_window_stays_within_the_limit(self):
        for limit in (1, 2, 3, 4, 5, 20, 50):
            with patch.object(agent, "MAX_HISTORY", limit):
                starts = []
                for turns in range(80):
                    chat = chat_of(turns, 10)
                    window = agent.history_window(chat)
                    self.assertTrue(1 <= len(window) <= limit, (limit, turns, len(window)))
                    self.assertEqual(window, chat[-len(window):])
                    if limit >= 4:  # below that run() drops the leading reply
                        self.assertEqual(window[0]["role"], "user", (limit, turns))
                    starts.append(window[0]["content"])
                if limit >= 20:  # about one move in limit/4 turns; a sliding window moves on every turn once it is full
                    moves = sum(a != b for a, b in zip(starts, starts[1:]))
                    self.assertLessEqual(moves, 80 // (limit // 4) + 1, limit)

    def test_history_is_dropped_in_blocks_when_the_prompt_is_over_budget(self):
        firsts = []
        with patch.object(agent, "PROMPT_BUDGET", agent.TOOLS_CHARS + 16000):
            for turns in range(60):
                msgs = [{"role": "system", "content": "s" * 1000}] + chat_of(turns, 300)
                last = msgs[-1]
                agent.fit_context(msgs)
                self.assertLessEqual(agent.prompt_chars(msgs), agent.PROMPT_BUDGET)
                self.assertGreaterEqual(agent.prompt_chars(msgs), min(agent.prompt_chars([{"content": "s" * 1000}]) + 600 * turns, agent.PROMPT_BUDGET * 7 // 8 - 600))
                self.assertEqual((msgs[0]["role"], msgs[1]["role"], msgs[-1]), ("system", "user", last))
                firsts.append(msgs[1]["content"])
        moves = sum(a != b for a, b in zip(firsts, firsts[1:]))
        full = sum(f != firsts[0] for f in firsts)  # turns after the first cut
        self.assertGreater(full, 20)
        self.assertLess(moves, full // 2)

    def test_a_chat_turn_uses_the_stepped_window(self):
        sent = []

        async def fake_llm_stream(msgs, think=None):
            sent.append([m["content"] for m in msgs[1:]])
            yield "msg", {"role": "assistant", "content": "ok"}

        async def turns():
            chat = {"id": "20260101-000000-abcd", "title": "t", "messages": chat_of(10, 10)}
            for _ in range(2):
                async for _event in agent.run(chat):
                    pass
                chat["messages"].append({"role": "user", "content": "again"})

        with patch.object(agent, "MAX_HISTORY", 20), patch.object(agent, "llm_stream", fake_llm_stream), \
                patch.object(agent, "save_chat", lambda chat: None), patch.object(agent, "system_prompt", lambda: "s"):
            asyncio.run(turns())
        self.assertEqual(len(sent), 2)
        self.assertEqual(sent[1][:len(sent[0])], sent[0])  # the second prompt only adds to the first


if __name__ == "__main__":
    unittest.main()
