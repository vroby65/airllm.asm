import json
import os
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen


BASE = os.environ.get("AIRLLM_URL", "http://127.0.0.1:8080")
KEY = os.environ.get("AIRLLM_KEY", "")
MODEL = "qwen2.5-7b-instruct"
MESSAGES = [{"role": "user", "content": "Rispondi soltanto con la parola Ciao."}]


def request(path, data=None, headers=None):
    return urlopen(
        Request(
            BASE + path,
            data=None if data is None else json.dumps(data).encode(),
            headers=headers or {},
        ),
        timeout=120,
    )


@unittest.skipUnless(KEY, "Impostare AIRLLM_KEY con la chiave della sessione live")
class API(unittest.TestCase):
    def setUp(self):
        self.headers = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}

    def chat(self, **options):
        return request(
            "/v1/chat/completions",
            {"model": MODEL, "messages": MESSAGES, "max_tokens": 64, "temperature": 0, **options},
            self.headers,
        )

    def test_health_and_models(self):
        with request("/health") as response:
            self.assertEqual(json.load(response)["status"], "ok")
        with request("/v1/models", headers=self.headers) as response:
            self.assertEqual(json.load(response)["data"][0]["id"], MODEL)

    def test_authentication(self):
        self.headers["Authorization"] = "Bearer chiave-errata"
        with self.assertRaises(HTTPError) as error:
            self.chat()
        self.assertEqual(error.exception.code, 401)

    def test_completion(self):
        with self.chat() as response:
            result = json.load(response)
        self.assertIn("ciao", result["choices"][0]["message"]["content"].lower())

    def test_streaming(self):
        output = []
        done = False
        with self.chat(stream=True) as response:
            for line in response:
                if line.startswith(b"data: [DONE]"):
                    done = True
                elif line.startswith(b"data: "):
                    for choice in json.loads(line[6:])["choices"]:
                        output.append(choice["delta"].get("content") or "")
        self.assertTrue(done)
        self.assertIn("ciao", "".join(output).lower())

    def test_tool_call(self):
        messages = [{"role": "user", "content": "Call get_temperature for Roma and report the temperature."}]
        tools = [{"type": "function", "function": {
            "name": "get_temperature",
            "parameters": {
                "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"],
            },
        }}]
        with self.chat(messages=messages, tools=tools, tool_choice="required") as response:
            choice = json.load(response)["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        tool_call = choice["message"]["tool_calls"][0]
        self.assertEqual(tool_call["function"]["name"], "get_temperature")
        self.assertEqual(json.loads(tool_call["function"]["arguments"])["city"].lower(), "roma")
        messages.extend([choice["message"], {
            "role": "tool", "tool_call_id": tool_call["id"], "content": '{"temperature_celsius": 27}',
        }])
        with self.chat(messages=messages, tools=tools, tool_choice="none") as response:
            self.assertIn("27", json.load(response)["choices"][0]["message"]["content"])

    def test_responses(self):
        with request("/v1/responses", {
            "model": MODEL, "input": MESSAGES[0]["content"], "max_output_tokens": 32, "temperature": 0,
        }, self.headers) as response:
            result = json.load(response)
        text = [item["text"] for message in result["output"] for item in message.get("content", [])
                if item["type"] == "output_text"]
        self.assertIn("ciao", "".join(text).lower())

    def test_messages(self):
        headers = {"x-api-key": KEY, "anthropic-version": "2023-06-01", "Content-Type": "application/json"}
        with request("/v1/messages/count_tokens", {"model": MODEL, "messages": MESSAGES}, headers) as response:
            self.assertGreater(json.load(response)["input_tokens"], 0)
        with request("/v1/messages", {
            "model": MODEL, "messages": MESSAGES, "max_tokens": 32, "temperature": 0,
        }, headers) as response:
            result = json.load(response)
        self.assertIn("ciao", result["content"][0]["text"].lower())


if __name__ == "__main__":
    unittest.main()
