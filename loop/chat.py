import argparse
import sys
from pathlib import Path


SYSTEM_PROMPT = (
    "Rispondi in italiano e rispetta la lunghezza richiesta dall'utente. "
    "Per le domande aperte, sviluppa i punti con spiegazioni ed esempi pertinenti."
)
MAX_NEW_TOKENS = 4096


def load_model(loop, device):
    from airllm import AutoModel

    model_path = Path(__file__).resolve().with_name("Qwen2.5-7B-Instruct")
    model = AutoModel.from_pretrained(
        str(model_path), device=device, prefetching=not loop, clean_memory_per_layer=False,
    )
    if loop:
        from qwen_loop import install_layer_loop

        install_layer_loop(model.model)
    return model


def encode_messages(model, messages, device):
    return model.tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt",
    ).to(device)


def main():
    parser = argparse.ArgumentParser(description="Chatta con Qwen2.5 7B tramite AirLLM. Ctrl+D per uscire.")
    parser.add_argument("domanda", nargs="?", help="Prima domanda della chat")
    parser.add_argument("--loop", action="store_true", help="Tre passaggi sui sei layer centrali (sperimentale)")
    args = parser.parse_args()
    first_question = args.domanda
    if first_question is not None and not first_question.strip():
        parser.error("Inserisci una domanda.")

    single_question = first_question is not None and not sys.stdin.isatty()
    generation_options = {"cache_implementation": "dynamic"} if args.loop else {}
    model = None
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    while True:
        try:
            question = (first_question if first_question is not None else input("Domanda: ")).strip()
        except EOFError:
            print()
            return
        first_question = None
        if not question:
            continue

        if model is None:
            import torch
            from transformers import TextStreamer

            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            model = load_model(args.loop, device)

        messages.append({"role": "user", "content": question})
        inputs = encode_messages(model, messages, device)
        output = model.generate(
            **inputs, **generation_options, max_new_tokens=MAX_NEW_TOKENS,
            streamer=TextStreamer(model.tokenizer, skip_prompt=True, skip_special_tokens=True),
        )
        if single_question:
            return

        prompt_length = inputs["input_ids"].shape[-1]
        reply = model.tokenizer.decode(output[0, prompt_length:], skip_special_tokens=True)
        messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
