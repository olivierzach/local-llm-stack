"""CPU-only protocol coverage; no MLX import, model load or listener."""
import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location(
    "qwen_mini_backend", Path(__file__).resolve().parents[1] / "scripts/serve-qwen-mini.py")
backend = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(backend)
TOOLS = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]


class QwenMiniProtocolTests(unittest.TestCase):
    def test_tool_stream_at_every_character_boundary(self):
        parser = backend.ToolStream(TOOLS)
        events = []
        for char in 'Checking.<tool_call>{"name":"read","arguments":{"path":"a"}}</tool_call>':
            events.extend(parser.feed(char))
        events.extend(parser.feed("", final=True))
        self.assertEqual("".join(event.get("content", "") for event in events), "Checking.")
        calls = [call for event in events for call in event.get("tool_calls", [])]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["index"], 0)
        self.assertTrue(calls[0]["id"].startswith("call_"))
        self.assertEqual(calls[0]["function"]["arguments"], '{"path": "a"}')
        self.assertEqual(parser.calls[0]["id"], calls[0]["id"])

    def test_multiple_tools_have_stable_distinct_ids_and_indexes(self):
        parser = backend.ToolStream(TOOLS)
        events = parser.feed('<tool_call>{"name":"read","arguments":{}}</tool_call>' * 2, final=True)
        calls = [event["tool_calls"][0] for event in events]
        self.assertEqual([call["index"] for call in calls], [0, 1])
        self.assertNotEqual(calls[0]["id"], calls[1]["id"])
        self.assertEqual(backend.ToolStream(TOOLS).calls, [])

    def test_malformed_or_unknown_tool_fails(self):
        for text in ('<tool_call>{', '<tool_call>{"name":"other","arguments":{}}</tool_call>',
                     '<tool_call>{"name":"read","arguments":[]}</tool_call>'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                backend.ToolStream(TOOLS).feed(text, final=True)

    def test_prior_tools_and_text_blocks_use_normalized_copy(self):
        body = {"messages": [
            {"role": "developer", "content": [{"type": "text", "text": "Rules"}]},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "read", "arguments": '{"path":"a"}'}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "contents"}], "tools": TOOLS}
        messages, tools = backend.prepare_messages(body)
        self.assertEqual(messages[0], {"role": "system", "content": "Rules"})
        self.assertEqual(messages[1]["tool_calls"][0]["function"]["arguments"], {"path": "a"})
        self.assertEqual(body["messages"][0]["role"], "developer")
        self.assertIsInstance(body["messages"][1]["tool_calls"][0]["function"]["arguments"], str)
        self.assertEqual(tools, TOOLS)

    def test_rejects_foreign_tool_result_and_template_overrides(self):
        with self.assertRaises(ValueError):
            backend.prepare_messages({"messages": [{"role": "tool", "tool_call_id": "foreign", "content": "x"}]})
        with self.assertRaises(ValueError):
            backend.prepare_messages({"messages": [{"role": "user", "content": "x"}], "chat_template": "custom"})

    def test_none_tool_choice_omits_tools(self):
        _, tools = backend.prepare_messages({"messages": [{"role": "user", "content": "x"}],
                                            "tools": TOOLS, "tool_choice": "none"})
        self.assertEqual(tools, [])


if __name__ == "__main__":
    unittest.main()
