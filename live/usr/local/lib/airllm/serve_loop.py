import hmac
import json
import re
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Empty

import torch
from chat import encode_messages, load_model
from transformers import StoppingCriteria, TextIteratorStreamer


MODEL = "qwen2.5-7b-instruct"
CONTEXT = 16384
TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def assistant_message(text, tools):
    calls = []
    names = {tool["function"]["name"] for tool in tools}
    for match in TOOL_CALL.finditer(text) if names else ():
        try:
            parsed = json.loads(match[1])
            name, arguments = parsed["name"], parsed["arguments"]
            if name not in names or not isinstance(arguments, (dict, str)):
                break
        except (ValueError, KeyError, TypeError):
            break
        calls.append({"id": "call_" + uuid.uuid4().hex, "type": "function", "function": {
            "name": name, "arguments": json.dumps(arguments, ensure_ascii=False) if isinstance(arguments, dict) else arguments,
        }})
    else:
        if calls:
            return {"role": "assistant", "content": TOOL_CALL.sub("", text).strip() or None, "tool_calls": calls}
    return {"role": "assistant", "content": text}


class StopOnDisconnect(StoppingCriteria):
    def __init__(self):
        self.stopped = threading.Event()

    def __call__(self, input_ids, scores, **kwargs):
        return self.stopped.is_set()


class Handler(BaseHTTPRequestHandler):
    def json_reply(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def event(self, payload):
        data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        self.wfile.write(f"data: {data}\n\n".encode())
        self.wfile.flush()

    def do_GET(self):
        if self.path == "/health":
            self.json_reply(200, {"status": "ok", "mode": "airllm-loop"})
        elif self.path == "/v1/models":
            self.json_reply(200, {"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "airllm"}]})
        else:
            self.json_reply(404, {"error": {"message": "Endpoint sconosciuto"}})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.json_reply(404, {"error": {"message": "In modalità loop usa /v1/chat/completions"}})
            return
        if not hmac.compare_digest(self.headers.get("Authorization", "").encode(), self.server.authorization):
            self.json_reply(401, {"error": {"message": "Chiave API non valida"}})
            return

        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 1024 * 1024:
                raise ValueError("Dimensione richiesta non valida")
            body = json.loads(self.rfile.read(length))
            messages = body["messages"]
            if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) and "role" in m for m in messages):
                raise ValueError("Fornisci almeno un messaggio")
            requested = body.get("max_completion_tokens", body.get("max_tokens", 256))
            if type(requested) is not int or requested <= 0:
                raise ValueError("max_tokens deve essere un intero positivo")
            tools = body.get("tools") or []
            if not isinstance(tools, list) or not all(tool["function"]["name"] for tool in tools):
                raise ValueError("Strumenti non validi")
            choice = body.get("tool_choice", "auto")
            if choice == "none":
                tools = []
            if isinstance(choice, dict):
                name = choice["function"]["name"]
                tools = [tool for tool in tools if tool["function"]["name"] == name]
                if not tools:
                    raise ValueError("Lo strumento richiesto manca dalla richiesta")
            if tools and (choice == "required" or isinstance(choice, dict)):
                instruction = "Respond with a call to one of the provided tools."
                if messages[0]["role"] == "system":
                    messages = [{**messages[0], "content": f"{messages[0]['content']}\n{instruction}"}, *messages[1:]]
                else:
                    messages = [{"role": "system", "content": instruction}, *messages]
            temperature = float(body.get("temperature", 0.7))
            if not 0 <= temperature <= 2:
                raise ValueError("temperature deve essere tra 0 e 2")
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            self.json_reply(400, {"error": {"message": str(error)}})
            return

        with self.server.generation_lock:
            try:
                if tools:
                    inputs = self.server.model.tokenizer.apply_chat_template(
                        messages, tools=tools, add_generation_prompt=True, tokenize=True,
                        return_dict=True, return_tensors="pt",
                    )
                else:
                    inputs = encode_messages(self.server.model, messages, "cpu")
                prompt_length = inputs.input_ids.shape[-1]
                limit = min(requested, CONTEXT - prompt_length)
                if limit <= 0:
                    self.json_reply(400, {"error": {"message": "Il prompt supera il contesto di 16384 token"}})
                    return
            except (ValueError, TypeError, KeyError) as error:
                self.json_reply(400, {"error": {"message": str(error)}})
                return

            options = dict(inputs, cache_implementation="dynamic", max_new_tokens=limit, do_sample=temperature > 0)
            if temperature > 0:
                options["temperature"] = temperature
            else:
                options.update(temperature=None, top_p=None, top_k=None)
            info = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": int(time.time()), "model": MODEL}
            stream = bool(body.get("stream"))
            try:
                if stream:
                    self.generate_stream(info, options, tools)
                else:
                    output = self.server.model.generate(**options)[0, prompt_length:]
                    text = self.server.model.tokenizer.decode(output, skip_special_tokens=True)
                    message = assistant_message(text, tools)
                    reason = self.finish_reason(message, output, limit)
                    self.json_reply(200, {**info, "object": "chat.completion",
                        "choices": [{"index": 0, "message": message, "finish_reason": reason}],
                        "usage": {"prompt_tokens": prompt_length, "completion_tokens": len(output),
                                  "total_tokens": prompt_length + len(output)},
                    })
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as error:
                self.log_error("Inferenza AirLLM: %s", error)
                if stream:
                    self.event({"error": {"message": "Inferenza AirLLM interrotta"}})
                else:
                    self.json_reply(500, {"error": {"message": "Inferenza AirLLM interrotta"}})

    def finish_reason(self, message, output, limit):
        if message.get("tool_calls"):
            return "tool_calls"
        eos = self.server.model.model.generation_config.eos_token_id
        return "length" if len(output) == limit and output[-1].item() not in eos else "stop"

    def generate_stream(self, info, options, tools):
        model = self.server.model
        streamer = TextIteratorStreamer(model.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=5)
        stop = StopOnDisconnect()

        def generate():
            try:
                return model.generate(**options, streamer=streamer, stopping_criteria=[stop])
            except Exception:
                streamer.end()
                raise

        def chunk(delta, reason=None):
            self.event({**info, "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]})

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.end_headers()
        chunk({"role": "assistant"})
        parts = []
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(generate)
            try:
                while True:
                    try:
                        text = next(streamer)
                    except Empty:
                        self.wfile.write(b": airllm-loop\n\n")
                        self.wfile.flush()
                        continue
                    except StopIteration:
                        break
                    if tools:
                        parts.append(text)
                    elif text:
                        chunk({"content": text})
            finally:
                stop.stopped.set()
        output = pending.result()[0, options["input_ids"].shape[-1]:]
        message = assistant_message("".join(parts), tools)
        if tools:
            if message.get("content"):
                chunk({"content": message["content"]})
            if message.get("tool_calls"):
                chunk({"tool_calls": [{**call, "index": index} for index, call in enumerate(message["tool_calls"])]})
        chunk({}, self.finish_reason(message, output, options["max_new_tokens"]))
        self.event("[DONE]")


if __name__ == "__main__":
    key = Path(sys.argv[1]).read_text().strip()
    torch.set_num_threads(int(sys.argv[2]))
    model = load_model(True, "cpu")
    with ThreadingHTTPServer(("0.0.0.0", 8080), Handler) as server:
        server.authorization = f"Bearer {key}".encode()
        server.model = model
        server.generation_lock = threading.Lock()
        print("AirLLM con loop pronto su porta 8080", flush=True)
        server.serve_forever()
