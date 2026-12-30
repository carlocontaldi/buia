"""What llm_stream() sends to llama-server, against a fake one.
Run: python -m unittest discover -s tests"""
import asyncio
import json
import unittest
from unittest.mock import patch

from test_video_api import agent  # also skips these tests when the agent's packages are missing


class SamplingTests(unittest.TestCase):
    def payload(self, model, think):
        import httpx
        sent, real = [], httpx.AsyncClient

        def handler(request):
            sent.append(json.loads(request.content))
            return httpx.Response(200, content=b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')

        async def resolve_model():
            return model

        async def turn():
            async for _ in agent.llm_stream([{"role": "user", "content": "hi"}], think):
                pass

        with patch.object(agent.models, "resolve_model", resolve_model), \
                patch.object(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw)):
            asyncio.run(turn())
        return sent[0]

    def test_qwen4_gets_the_sampling_of_its_model_card(self):
        keys = ("temperature", "top_p", "top_k", "min_p", "presence_penalty")
        for think, want in ((True, (1.0, 0.95, 20, 0.0, 0.0)), (None, (1.0, 0.95, 20, 0.0, 0.0)), (False, (0.7, 0.8, 20, 0.0, 1.5))):
            with self.subTest(think=think):
                sent = self.payload("unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M", think)
                self.assertEqual(tuple(sent[k] for k in keys), want)

    def test_the_smallest_qwen4_quants_get_what_stops_them_looping(self):
        for tag, want in (("IQ2_XXS", (0.01, 1.5)), ("UD-IQ1_S", (0.01, 1.5)), ("IQ1_M", (0.01, 1.5)), ("IQ2_XS", (0.0, 0.0))):
            with self.subTest(tag=tag):
                sent = self.payload(f"unsloth/Qwen4-35B-A3B-GGUF:{tag}", True)
                self.assertEqual((sent["min_p"], sent["presence_penalty"]), want)

    def test_other_models_keep_the_server_s_sampling(self):
        for model in ("unsloth/Qwen3-4B-GGUF:Q5_K_M", "Qwen/Qwen-4B-Chat-GGUF:Q4_0", "o/Qwen3.8-27B-GGUF:Q4_0", "o/Qwen4.5-9B-GGUF:Q4_0"):
            with self.subTest(model=model):
                self.assertEqual(set(self.payload(model, False)), {"model", "messages", "tools", "stream", "chat_template_kwargs"})


if __name__ == "__main__":
    unittest.main()
