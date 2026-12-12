import shutil
import sys
import tempfile
from pathlib import Path


def main(airllm_project):
    sys.path.insert(0, str(airllm_project))
    import torch
    from airllm import AutoModel
    from airllm.utils import split_and_save_layers
    from qwen_loop import install_layer_loop
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    torch.set_num_threads(1)
    torch.manual_seed(42)
    reference = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=32, hidden_size=16, intermediate_size=24, num_hidden_layers=28,
        num_attention_heads=2, num_key_value_heads=1,
    )).eval()
    with tempfile.TemporaryDirectory() as directory, torch.inference_mode():
        source = Path(directory, "source")
        packaged = Path(directory, "packaged")
        packaged.mkdir()
        reference.save_pretrained(source, max_shard_size=10000)
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0})), unk_token="[UNK]")
        tokenizer.save_pretrained(source)
        split_and_save_layers(source, layer_shards_saving_path=packaged)
        for path in source.glob("*.json"):
            shutil.copy2(path, packaged / path.name)
        assert len(list((packaged / "splitted_model").glob("model.layers.*.safetensors"))) == 28
        assert not list(packaged.glob("*.safetensors"))

        streamed = AutoModel.from_pretrained(str(packaged), device="cpu", prefetching=False, clean_memory_per_layer=False)
        visited = []
        for index, layer in enumerate(streamed.model.model.layers):
            layer.register_forward_pre_hook(lambda module, args, i=index: visited.append(i))
        ids = torch.tensor([[3, 4, 5]])
        plain = reference(ids, use_cache=True)
        install_layer_loop(reference)
        install_layer_loop(streamed.model)
        actual = streamed(ids, use_cache=True)
        expected = reference(ids, use_cache=True)
        torch.testing.assert_close(actual.logits, expected.logits)
        assert not torch.allclose(actual.logits, plain.logits)
        order = list(range(17)) + list(range(11, 17)) * 2 + list(range(17, 28))
        assert visited == order
        for index in range(11, 17):
            cached = actual.past_key_values.layers[index]
            original = plain.past_key_values.layers[index]
            torch.testing.assert_close(cached.keys, original.keys)
            torch.testing.assert_close(cached.values, original.values)

        for token in (6, 7):
            visited.clear()
            ids = torch.tensor([[token]])
            actual = streamed(ids, past_key_values=actual.past_key_values, use_cache=True)
            expected = reference(ids, past_key_values=expected.past_key_values, use_cache=True)
            assert visited == order
            torch.testing.assert_close(actual.logits, expected.logits)
            assert all(actual.past_key_values.get_seq_length(i) == token - 2 for i in range(28))
    print("28 shard, ordine del loop, logits e cache KV verificati")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
