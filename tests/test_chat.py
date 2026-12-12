import io
import runpy
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import Mock, patch


CHAT = runpy.run_path(str(Path(__file__).resolve().parents[1] / "live/usr/local/bin/airllm-chat"))


class Chat(unittest.TestCase):
    def test_failed_service_is_reported_without_waiting(self):
        with patch.dict(CHAT["wait_for_model"].__globals__, {
            "urlopen": Mock(side_effect=ConnectionRefusedError),
        }):
            with patch("subprocess.run", return_value=CompletedProcess([], 0, stdout="failed\n")):
                with patch("time.sleep", side_effect=AssertionError("La chat sta ancora aspettando")):
                    with self.assertRaisesRegex(RuntimeError, "journalctl"):
                        CHAT["wait_for_model"]()

    def test_streamed_reply(self):
        events = b'data: {"choices":[{"delta":{"content":"Ciao"}}]}\n\ndata: [DONE]\n'
        with patch.dict(CHAT["complete"].__globals__, {"urlopen": lambda *args, **kwargs: io.BytesIO(events)}):
            with redirect_stdout(io.StringIO()) as output:
                reply = CHAT["complete"]([{"role": "user", "content": "Saluta"}], "local-key")
        self.assertEqual(reply, "Ciao")
        self.assertEqual(output.getvalue(), "Ciao")

    def test_two_turns_are_saved_and_sent_as_history(self):
        calls = []

        def complete(messages, key):
            calls.append(messages)
            return "Risposta"

        with tempfile.TemporaryDirectory() as folder, patch.dict("os.environ", {"HOME": folder}):
            with patch.dict(CHAT["main"].__globals__, {"wait_for_model": lambda: None, "complete": complete}):
                with patch("subprocess.check_output", return_value="key\n"), patch("os.umask"):
                    with patch("builtins.input", side_effect=["Prima", "Seconda", EOFError]), redirect_stdout(io.StringIO()):
                        with self.assertRaises(EOFError):
                            CHAT["main"]()
            log, = (Path(folder) / "Dati").glob("chat-*.md")
            self.assertEqual(log.read_text(), "## Tu\n\nPrima\n\n## AirLLM\n\nRisposta\n\n"
                                              "## Tu\n\nSeconda\n\n## AirLLM\n\nRisposta\n\n")
        self.assertEqual([turn["content"] for turn in calls[-1]], ["Prima", "Risposta", "Seconda"])
