import io
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import chat


class ChatTest(unittest.TestCase):
    def test_eof_exits_cleanly(self):
        result = subprocess.run(
            [sys.executable, str(Path(__file__).with_name("chat.py"))],
            input="", capture_output=True, text=True,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")

    def test_conversation_and_single_question(self):
        cases = [
            ([], False, ["Prima domanda", " ", "Seconda domanda"], 2, False),
            (["Prima domanda"], True, ["Seconda domanda"], 2, False),
            (["Prima domanda"], False, [], 1, False),
            (["--loop", "Prima domanda"], True, ["Seconda domanda"], 2, True),
        ]
        for arguments, terminal, questions, turns, looping in cases:
            with self.subTest(arguments=arguments, terminal=terminal):
                prompts = []
                input_ids = Mock(shape=(1, 3))
                output_ids = MagicMock()
                output_ids.__getitem__.return_value = [42]
                model = Mock()
                model.generate.return_value = output_ids
                model.tokenizer.decode.return_value = "Risposta di Qwen"
                airllm = Mock()
                airllm.AutoModel.from_pretrained.return_value = model
                torch = Mock()
                torch.cuda.is_available.return_value = looping
                qwen_loop = Mock()
                inputs = Mock()
                inputs.to.return_value = {"input_ids": input_ids}

                def apply_chat_template(messages, **kwargs):
                    prompts.append(messages.copy())
                    return inputs

                model.tokenizer.apply_chat_template.side_effect = apply_chat_template
                with (
                    patch.dict(sys.modules, airllm=airllm, transformers=Mock(), torch=torch, qwen_loop=qwen_loop),
                    patch.object(sys, "argv", ["chat.py", *arguments]),
                    patch.object(sys.stdin, "isatty", return_value=terminal),
                    patch("builtins.input", side_effect=[*questions, EOFError]) as read_input,
                    redirect_stdout(io.StringIO()),
                ):
                    chat.main()

                airllm.AutoModel.from_pretrained.assert_called_once()
                device = "cuda:0" if looping else "cpu"
                self.assertEqual(airllm.AutoModel.from_pretrained.call_args.kwargs["device"], device)
                inputs.to.assert_called_with(device)
                if looping:
                    qwen_loop.install_layer_loop.assert_called_once_with(model.model)
                else:
                    qwen_loop.install_layer_loop.assert_not_called()
                self.assertEqual(model.generate.call_count, turns)
                self.assertEqual(read_input.call_count, len(questions) + (turns > 1))
                for call in model.generate.call_args_list:
                    self.assertEqual(call.kwargs["max_new_tokens"], 4096)
                    self.assertEqual(call.kwargs.get("cache_implementation"), "dynamic" if looping else None)
                self.assertEqual(prompts[0][-1], {"role": "user", "content": "Prima domanda"})
                if turns == 2:
                    self.assertEqual(prompts[1][1:], [
                        {"role": "user", "content": "Prima domanda"},
                        {"role": "assistant", "content": "Risposta di Qwen"},
                        {"role": "user", "content": "Seconda domanda"},
                    ])
                    output_ids.__getitem__.assert_called_with((0, slice(3, None)))
                    model.tokenizer.decode.assert_called_with([42], skip_special_tokens=True)


if __name__ == "__main__":
    unittest.main()
