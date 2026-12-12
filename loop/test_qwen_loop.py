import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from qwen_loop import install_layer_loop


class QwenLoopTest(unittest.TestCase):
    def test_loop_preserves_one_cache_entry_per_token(self):
        torch.manual_seed(42)
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=32, hidden_size=16, intermediate_size=24,
            num_hidden_layers=28, num_attention_heads=2, num_key_value_heads=1,
        )).eval()
        input_ids = torch.tensor([[3, 4, 5]])
        with torch.inference_mode():
            baseline = model(input_ids, use_cache=True)

        visited = []
        for index, layer in enumerate(model.model.layers):
            layer.register_forward_pre_hook(lambda module, args, i=index: visited.append(i))
        install_layer_loop(model)
        expected_order = list(range(17)) + list(range(11, 17)) * 2 + list(range(17, 28))

        with torch.inference_mode():
            result = model(input_ids, use_cache=True)
            self.assertEqual(visited, expected_order)
            self.assertFalse(torch.allclose(result.logits, baseline.logits))
            for index in range(11, 17):
                actual = result.past_key_values.layers[index]
                original = baseline.past_key_values.layers[index]
                torch.testing.assert_close(actual.keys, original.keys)
                torch.testing.assert_close(actual.values, original.values)

            for token in (6, 7):
                visited.clear()
                result = model(torch.tensor([[token]]), past_key_values=result.past_key_values, use_cache=True)
                self.assertEqual(visited, expected_order)
                for index in range(28):
                    self.assertEqual(result.past_key_values.get_seq_length(index), token - 2)
                self.assertTrue(torch.isfinite(result.logits).all())


if __name__ == "__main__":
    unittest.main()
