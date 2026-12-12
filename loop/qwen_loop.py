def install_layer_loop(model):
    """Apply three damped steps to Qwen2.5 7B's six middle layers."""
    first, stop = 11, 17
    block = model.model.layers[first:stop]
    passes = 3
    block_input = None
    refining = False

    def capture_input(_module, args, kwargs):
        nonlocal block_input
        if not refining:
            block_input = (args[0], kwargs)

    def refine_output(_module, _args, output):
        nonlocal block_input, refining
        if refining:
            return

        hidden_states, layer_kwargs = block_input
        block_input = None
        cache = layer_kwargs["past_key_values"]
        past_length = cache.get_seq_length(first) - hidden_states.shape[-2] if cache is not None else 0
        if past_length:
            # Retain the KV written by the standard pass. Further passes see the original prefix.
            saved_cache = [(layer, layer.keys, layer.values) for layer in cache.layers[first:stop]]
        else:
            saved_cache = []
            layer_kwargs = {**layer_kwargs, "past_key_values": None, "use_cache": False}

        hidden_states = hidden_states.lerp(output, 1 / passes)
        refining = True
        try:
            for _ in range(passes - 1):
                for layer, _, _ in saved_cache:
                    layer.crop(past_length)

                output = hidden_states
                for layer in block:
                    output = layer(output, **layer_kwargs)
                hidden_states = hidden_states.lerp(output, 1 / passes)
        finally:
            for layer, keys, values in saved_cache:
                layer.keys, layer.values = keys, values
            refining = False

        return hidden_states

    block[0].register_forward_pre_hook(capture_input, with_kwargs=True)
    block[-1].register_forward_hook(refine_output)
