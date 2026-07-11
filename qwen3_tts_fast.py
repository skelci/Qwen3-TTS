import hashlib
import time
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers.cache_utils import DynamicCache, StaticCache
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask


@dataclass
class FastTTSStats:
    ar_time: float
    decode_time: float
    speech_tokens: int
    code_digest: str

    @property
    def total_time(self) -> float:
        return self.ar_time + self.decode_time

    @property
    def speech_tokens_per_second(self) -> float:
        return self.speech_tokens / self.ar_time if self.ar_time > 0 else 0.0


def _cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _timed(fn):
    _cuda_sync()
    start = time.perf_counter()
    result = fn()
    _cuda_sync()
    return result, time.perf_counter() - start


def _apply_repetition_penalty(logits: torch.Tensor, generated: List[torch.Tensor], penalty: float) -> torch.Tensor:
    if penalty is None or penalty == 1.0 or not generated:
        return logits

    token_ids = torch.cat(generated, dim=-1)
    gathered = torch.gather(logits, 1, token_ids)
    adjusted = torch.where(gathered < 0, gathered * penalty, gathered / penalty)
    return logits.scatter(1, token_ids, adjusted)


def _filter_top_k_top_p(logits: torch.Tensor, top_k: Optional[int], top_p: Optional[float]) -> torch.Tensor:
    if top_k is not None and top_k > 0 and top_k < logits.shape[-1]:
        threshold = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < threshold, -torch.inf)

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cumulative_probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        sorted_remove = cumulative_probs > top_p
        sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
        sorted_remove[..., 0] = False
        remove = sorted_remove.scatter(1, sorted_indices, sorted_remove)
        logits = logits.masked_fill(remove, -torch.inf)

    return logits


def _sample_token(
    logits: torch.Tensor,
    *,
    do_sample: bool,
    top_k: Optional[int],
    top_p: Optional[float],
    temperature: Optional[float],
    suppress_tokens: Optional[torch.Tensor] = None,
    eos_token_id: Optional[int] = None,
    block_eos: bool = False,
    generated: Optional[List[torch.Tensor]] = None,
    repetition_penalty: Optional[float] = None,
) -> torch.Tensor:
    scores = logits[:, -1, :].float()

    if suppress_tokens is not None and suppress_tokens.numel() > 0:
        scores[:, suppress_tokens] = -torch.inf
    if block_eos and eos_token_id is not None:
        scores[:, eos_token_id] = -torch.inf

    scores = _apply_repetition_penalty(scores, generated or [], repetition_penalty or 1.0)

    if not do_sample:
        return torch.argmax(scores, dim=-1, keepdim=True)

    if temperature is not None and temperature > 0:
        scores = scores / temperature
    scores = _filter_top_k_top_p(scores, top_k, top_p)
    probs = torch.softmax(scores, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def _code_predictor_model_forward_fast(
    decoder,
    inputs_embeds: torch.Tensor,
    past_key_values=None,
    cache_position: Optional[torch.Tensor] = None,
):
    if past_key_values is None:
        past_key_values = DynamicCache()

    if cache_position is None:
        past_seen_tokens = past_key_values.get_seq_length()
        cache_position = torch.arange(
            past_seen_tokens,
            past_seen_tokens + inputs_embeds.shape[1],
            device=inputs_embeds.device,
        )
    position_ids = cache_position.unsqueeze(0)

    mask_kwargs = {
        "config": decoder.config,
        "input_embeds": inputs_embeds,
        "attention_mask": None,
        "cache_position": cache_position,
        "past_key_values": past_key_values,
    }
    causal_mask_mapping = {"full_attention": create_causal_mask(**mask_kwargs)}
    if getattr(decoder, "has_sliding_layers", False):
        causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)

    hidden_states = inputs_embeds
    position_embeddings = decoder.rotary_emb(hidden_states, position_ids)

    for decoder_layer in decoder.layers[: decoder.config.num_hidden_layers]:
        layer_outputs = decoder_layer(
            hidden_states,
            attention_mask=causal_mask_mapping[decoder_layer.attention_type],
            position_ids=position_ids,
            past_key_values=past_key_values,
            output_attentions=False,
            use_cache=True,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
        )
        hidden_states = layer_outputs[0]

    hidden_states = decoder.norm(hidden_states)
    return hidden_states, past_key_values


def _talker_model_forward_fast(decoder, inputs_embeds: torch.Tensor, past_key_values=None):
    if past_key_values is None:
        past_key_values = DynamicCache()

    past_seen_tokens = past_key_values.get_seq_length()
    cache_position = torch.arange(
        past_seen_tokens,
        past_seen_tokens + inputs_embeds.shape[1],
        device=inputs_embeds.device,
    )
    position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
    text_position_ids = position_ids[0]

    causal_mask = create_causal_mask(
        config=decoder.config,
        input_embeds=inputs_embeds,
        attention_mask=None,
        cache_position=cache_position,
        past_key_values=past_key_values,
        position_ids=text_position_ids,
    )

    hidden_states = inputs_embeds
    position_embeddings = decoder.rotary_emb(hidden_states, position_ids)

    for decoder_layer in decoder.layers:
        layer_outputs = decoder_layer(
            hidden_states,
            attention_mask=causal_mask,
            position_ids=text_position_ids,
            past_key_values=past_key_values,
            output_attentions=False,
            use_cache=True,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
        )
        hidden_states = layer_outputs[0]

    hidden_states = decoder.norm(hidden_states)
    return hidden_states, past_key_values


def _fast_code_predictor_generate(
    talker,
    past_hidden: torch.Tensor,
    first_codebook_token: torch.Tensor,
    *,
    do_sample: bool,
    top_k: Optional[int],
    top_p: Optional[float],
    temperature: Optional[float],
    static_cache: Optional[StaticCache] = None,
    static_cache_positions: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    predictor = talker.code_predictor
    predictor_dtype = next(predictor.parameters()).dtype
    num_extra_groups = talker.config.num_code_groups - 1
    if static_cache is not None:
        static_cache.reset()
        past_key_values = static_cache
    else:
        past_key_values = None

    last_id_hidden = talker.get_input_embeddings()(first_codebook_token).to(dtype=predictor_dtype)
    inputs_embeds = torch.cat((past_hidden.to(dtype=predictor_dtype), last_id_hidden), dim=1)
    inputs_embeds = predictor.small_to_mtp_projection(inputs_embeds)

    prefill_cache_position = (
        static_cache_positions[: inputs_embeds.shape[1]] if static_cache_positions is not None else None
    )
    hidden_states, past_key_values = _code_predictor_model_forward_fast(
        predictor.model,
        inputs_embeds,
        past_key_values,
        prefill_cache_position,
    )
    generation_steps = inputs_embeds.shape[1] - 2
    logits = predictor.lm_head[generation_steps](hidden_states)
    next_token = _sample_token(
        logits,
        do_sample=do_sample,
        top_k=top_k,
        top_p=top_p,
        temperature=temperature,
    )
    generated = [next_token]
    generation_steps += 1

    while len(generated) < num_extra_groups:
        inputs_embeds = predictor.model.get_input_embeddings()[generation_steps - 1](next_token)
        inputs_embeds = predictor.small_to_mtp_projection(inputs_embeds)
        decode_cache_position = (
            static_cache_positions[generation_steps + 1 : generation_steps + 2]
            if static_cache_positions is not None
            else None
        )

        hidden_states, past_key_values = _code_predictor_model_forward_fast(
            predictor.model,
            inputs_embeds,
            past_key_values,
            decode_cache_position,
        )
        logits = predictor.lm_head[generation_steps](hidden_states)
        generation_steps += 1
        next_token = _sample_token(
            logits,
            do_sample=do_sample,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
        )
        generated.append(next_token)

    return torch.cat(generated, dim=-1)


class _CUDAGraphCodePredictor:
    """Capture the complete 15-token code-predictor chain as one CUDA launch."""

    def __init__(
        self,
        talker,
        *,
        do_sample: bool,
        top_k: Optional[int],
        top_p: Optional[float],
        temperature: Optional[float],
    ):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA graphs require CUDA")

        self.talker = talker
        self.do_sample = do_sample
        self.top_k = top_k
        self.top_p = top_p
        self.temperature = temperature
        self.device = talker.device
        self.cache = StaticCache(
            config=talker.code_predictor.model.config,
            max_cache_len=talker.config.num_code_groups + 1,
        )
        self.cache_positions = torch.arange(
            talker.config.num_code_groups + 1,
            device=self.device,
            dtype=torch.long,
        )
        self.static_past_hidden = torch.zeros(
            (1, 1, talker.config.hidden_size),
            device=self.device,
            dtype=next(talker.code_predictor.parameters()).dtype,
        )
        self.static_first_token = torch.zeros((1, 1), device=self.device, dtype=torch.long)
        self.graph = torch.cuda.CUDAGraph()
        self.output = None
        self._capture()

    @property
    def key(self) -> Tuple[Any, ...]:
        return (self.do_sample, self.top_k, self.top_p, self.temperature)

    def _run_chain(self) -> torch.Tensor:
        self.cache.reset()
        return _fast_code_predictor_generate(
            self.talker,
            self.static_past_hidden,
            self.static_first_token,
            do_sample=self.do_sample,
            top_k=self.top_k,
            top_p=self.top_p,
            temperature=self.temperature,
            static_cache=self.cache,
            static_cache_positions=self.cache_positions,
        )

    def _capture(self) -> None:
        current_stream = torch.cuda.current_stream(self.device)
        warmup_stream = torch.cuda.Stream(device=self.device)
        warmup_stream.wait_stream(current_stream)
        with torch.cuda.stream(warmup_stream):
            for _ in range(3):
                self._run_chain()
        current_stream.wait_stream(warmup_stream)
        torch.cuda.synchronize(self.device)

        with torch.cuda.graph(self.graph):
            self.output = self._run_chain()

    def __call__(self, past_hidden: torch.Tensor, first_token: torch.Tensor) -> torch.Tensor:
        self.static_past_hidden.copy_(past_hidden)
        self.static_first_token.copy_(first_token)
        self.graph.replay()
        return self.output


def _get_cuda_graph_predictor(
    talker,
    *,
    do_sample: bool,
    top_k: Optional[int],
    top_p: Optional[float],
    temperature: Optional[float],
) -> _CUDAGraphCodePredictor:
    key = (do_sample, top_k, top_p, temperature)
    runner = getattr(talker, "_fast_cuda_graph_predictor", None)
    if runner is None or runner.key != key:
        runner = _CUDAGraphCodePredictor(
            talker,
            do_sample=do_sample,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
        )
        talker._fast_cuda_graph_predictor = runner
    return runner


def _build_single_talker_inputs(
    model,
    *,
    input_id: torch.Tensor,
    ref_id: Optional[torch.Tensor],
    voice_clone_prompt: Optional[Dict[str, Any]],
    language: str,
    speaker: Optional[str],
    non_streaming_mode: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    talker = model.talker
    device = talker.device

    voice_clone_spk_embeds = model.generate_speaker_prompt(voice_clone_prompt) if voice_clone_prompt is not None else None
    if voice_clone_spk_embeds is None:
        if speaker:
            if speaker.lower() not in model.config.talker_config.spk_id:
                raise NotImplementedError(f"Speaker {speaker} not implemented")
            spk_id = model.config.talker_config.spk_id[speaker.lower()]
            speaker_embed = talker.get_input_embeddings()(torch.tensor(spk_id, device=device, dtype=input_id.dtype))
        else:
            speaker_embed = None
    else:
        if voice_clone_prompt["x_vector_only_mode"][0] or voice_clone_prompt["icl_mode"][0]:
            speaker_embed = voice_clone_spk_embeds[0]
        else:
            speaker_embed = None

    if language.lower() == "auto":
        language_id = None
    else:
        if language.lower() not in model.config.talker_config.codec_language_id:
            raise NotImplementedError(f"Language {language} not implemented")
        language_id = model.config.talker_config.codec_language_id[language.lower()]

    tts_bos_embed, tts_eos_embed, tts_pad_embed = talker.text_projection(
        talker.get_text_embeddings()(
            torch.tensor(
                [[model.config.tts_bos_token_id, model.config.tts_eos_token_id, model.config.tts_pad_token_id]],
                device=device,
                dtype=input_id.dtype,
            )
        )
    ).chunk(3, dim=1)

    if language_id is None:
        codec_prefill = [[
            model.config.talker_config.codec_nothink_id,
            model.config.talker_config.codec_think_bos_id,
            model.config.talker_config.codec_think_eos_id,
        ]]
    else:
        codec_prefill = [[
            model.config.talker_config.codec_think_id,
            model.config.talker_config.codec_think_bos_id,
            language_id,
            model.config.talker_config.codec_think_eos_id,
        ]]

    codec_input_0 = talker.get_input_embeddings()(
        torch.tensor(codec_prefill, device=device, dtype=input_id.dtype)
    )
    codec_input_1 = talker.get_input_embeddings()(
        torch.tensor(
            [[model.config.talker_config.codec_pad_id, model.config.talker_config.codec_bos_id]],
            device=device,
            dtype=input_id.dtype,
        )
    )
    if speaker_embed is None:
        codec_input = torch.cat([codec_input_0, codec_input_1], dim=1)
    else:
        codec_input = torch.cat([codec_input_0, speaker_embed.view(1, 1, -1), codec_input_1], dim=1)

    role_embed = talker.text_projection(talker.get_text_embeddings()(input_id[:, :3]))
    prefix_embed = torch.cat(
        (tts_pad_embed.expand(-1, codec_input.shape[1] - 2, -1), tts_bos_embed),
        dim=1,
    ) + codec_input[:, :-1]
    talker_input_embed = torch.cat((role_embed, prefix_embed), dim=1)

    if voice_clone_prompt is not None and voice_clone_prompt["ref_code"] is not None and voice_clone_prompt["icl_mode"][0]:
        icl_input_embed, trailing_text_hidden = model.generate_icl_prompt(
            text_id=input_id[:, 3:-5],
            ref_id=ref_id[:, 3:-2],
            ref_code=voice_clone_prompt["ref_code"][0].to(device),
            tts_pad_embed=tts_pad_embed,
            tts_eos_embed=tts_eos_embed,
            non_streaming_mode=non_streaming_mode,
        )
        talker_input_embed = torch.cat([talker_input_embed, icl_input_embed], dim=1)
    else:
        talker_input_embed = torch.cat(
            [
                talker_input_embed,
                talker.text_projection(talker.get_text_embeddings()(input_id[:, 3:4])) + codec_input[:, -1:],
            ],
            dim=1,
        )
        if non_streaming_mode:
            talker_input_embed = talker_input_embed[:, :-1]
            text_embeds = torch.cat(
                (talker.text_projection(talker.get_text_embeddings()(input_id[:, 3:-5])), tts_eos_embed),
                dim=1,
            )
            text_codec_pad = talker.get_input_embeddings()(
                torch.tensor(
                    [[model.config.talker_config.codec_pad_id] * (input_id[:, 3:-5].shape[1] + 1)],
                    device=device,
                    dtype=input_id.dtype,
                )
            )
            talker_input_embed = torch.cat(
                [
                    talker_input_embed,
                    text_embeds + text_codec_pad,
                    tts_pad_embed
                    + talker.get_input_embeddings()(
                        torch.tensor([[model.config.talker_config.codec_bos_id]], device=device, dtype=input_id.dtype)
                    ),
                ],
                dim=1,
            )
            trailing_text_hidden = tts_pad_embed
        else:
            trailing_text_hidden = torch.cat(
                (talker.text_projection(talker.get_text_embeddings()(input_id[:, 4:-5])), tts_eos_embed),
                dim=1,
            )

    return talker_input_embed, trailing_text_hidden, tts_pad_embed


def _generate_codes_fast(
    model,
    *,
    input_ids: List[torch.Tensor],
    ref_ids: Optional[List[Optional[torch.Tensor]]],
    voice_clone_prompt: Optional[Dict[str, Any]],
    languages: List[str],
    non_streaming_mode: bool,
    max_new_tokens: int,
    do_sample: bool,
    top_k: int,
    top_p: float,
    temperature: float,
    repetition_penalty: float,
    subtalker_dosample: bool,
    subtalker_top_k: int,
    subtalker_top_p: float,
    subtalker_temperature: float,
    static_predictor_cache: bool = False,
    cuda_graph_predictor: bool = False,
    eos_token_id: Optional[int] = None,
    speakers: Optional[List[Optional[str]]] = None,
) -> List[torch.Tensor]:
    if len(input_ids) != 1:
        raise NotImplementedError("Fast path is intentionally batch=1 only.")

    talker = model.talker
    speaker = speakers[0] if speakers else None
    eos_token_id = eos_token_id if eos_token_id is not None else model.config.talker_config.codec_eos_token_id

    talker_input_embeds, trailing_text_hidden, tts_pad_embed = _build_single_talker_inputs(
        model,
        input_id=input_ids[0],
        ref_id=ref_ids[0] if ref_ids else None,
        voice_clone_prompt=voice_clone_prompt,
        language=languages[0],
        speaker=speaker,
        non_streaming_mode=non_streaming_mode,
    )

    hidden_states, past_key_values = _talker_model_forward_fast(talker.model, talker_input_embeds)
    logits = talker.codec_head(hidden_states)
    past_hidden = hidden_states[:, -1:, :]
    generation_step = 0
    generated_first_tokens: List[torch.Tensor] = []
    generated_codes: List[torch.Tensor] = []
    suppress_tokens = torch.tensor(
        [
            i
            for i in range(model.config.talker_config.vocab_size - 1024, model.config.talker_config.vocab_size)
            if i != eos_token_id
        ],
        device=talker_input_embeds.device,
        dtype=torch.long,
    )
    predictor_static_cache = None
    predictor_static_cache_positions = None
    graph_predictor = None
    if cuda_graph_predictor:
        try:
            graph_predictor = _get_cuda_graph_predictor(
                talker,
                do_sample=subtalker_dosample,
                top_k=subtalker_top_k,
                top_p=subtalker_top_p,
                temperature=subtalker_temperature,
            )
        except Exception as exc:
            warnings.warn(
                f"CUDA graph predictor capture failed; falling back to StaticCache: {exc}",
                RuntimeWarning,
            )
            static_predictor_cache = True

    if static_predictor_cache and graph_predictor is None:
        predictor_static_cache = StaticCache(
            config=talker.code_predictor.model.config,
            max_cache_len=talker.config.num_code_groups + 1,
        )
        predictor_static_cache_positions = torch.arange(
            talker.config.num_code_groups + 1,
            device=talker_input_embeds.device,
            dtype=torch.long,
        )

    next_first_token = _sample_token(
        logits,
        do_sample=do_sample,
        top_k=top_k,
        top_p=top_p,
        temperature=temperature,
        suppress_tokens=suppress_tokens,
        eos_token_id=eos_token_id,
        block_eos=True,
        generated=generated_first_tokens,
        repetition_penalty=repetition_penalty,
    )

    while len(generated_first_tokens) < max_new_tokens:
        block_eos = len(generated_first_tokens) < 2
        if not block_eos and int(next_first_token.item()) == eos_token_id:
            break

        generated_first_tokens.append(next_first_token)
        if graph_predictor is not None:
            predictor_sequences = graph_predictor(past_hidden, next_first_token)
        else:
            predictor_sequences = _fast_code_predictor_generate(
                talker,
                past_hidden,
                next_first_token,
                do_sample=subtalker_dosample,
                top_k=subtalker_top_k,
                top_p=subtalker_top_p,
                temperature=subtalker_temperature,
                static_cache=predictor_static_cache,
                static_cache_positions=predictor_static_cache_positions,
            )
        codec_ids = torch.cat((next_first_token, predictor_sequences), dim=-1)
        # CUDA graph outputs reuse fixed storage on every replay.
        generated_codes.append(codec_ids.squeeze(0).clone() if graph_predictor is not None else codec_ids.squeeze(0))

        codec_hiddens = torch.cat(
            [talker.get_input_embeddings()(next_first_token)]
            + [
                talker.code_predictor.get_input_embeddings()[i](predictor_sequences[..., i : i + 1])
                for i in range(talker.config.num_code_groups - 1)
            ],
            dim=1,
        )
        inputs_embeds = codec_hiddens.sum(1, keepdim=True)
        if generation_step < trailing_text_hidden.shape[1]:
            inputs_embeds = inputs_embeds + trailing_text_hidden[:, generation_step].unsqueeze(1)
        else:
            inputs_embeds = inputs_embeds + tts_pad_embed

        hidden_states, past_key_values = _talker_model_forward_fast(
            talker.model,
            inputs_embeds,
            past_key_values,
        )
        past_hidden = hidden_states[:, -1:, :]
        generation_step += 1
        logits = talker.codec_head(hidden_states)

        next_first_token = _sample_token(
            logits,
            do_sample=do_sample,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            suppress_tokens=suppress_tokens,
            eos_token_id=eos_token_id,
            block_eos=len(generated_first_tokens) < 2,
            generated=generated_first_tokens,
            repetition_penalty=repetition_penalty,
        )

    if not generated_codes:
        return [torch.empty((0, talker.config.num_code_groups), device=talker_input_embeds.device, dtype=torch.long)]
    return [torch.stack(generated_codes, dim=0)]


@torch.inference_mode()
def generate_voice_clone_fast(
    tts,
    *,
    text: str,
    language: str,
    voice_clone_prompt,
    non_streaming_mode: bool,
    **kwargs,
):
    input_ids = tts._tokenize_texts([tts._build_assistant_text(text)])
    prompt_dict = tts._prompt_items_to_voice_clone_prompt(voice_clone_prompt)

    ref_ids = []
    for item in voice_clone_prompt:
        if item.ref_text:
            ref_ids.append(tts._tokenize_texts([tts._build_ref_text(item.ref_text)])[0])
        else:
            ref_ids.append(None)

    gen_kwargs = tts._merge_generate_kwargs(**kwargs)

    talker_codes_list, ar_time = _timed(
        lambda: _generate_codes_fast(
            tts.model,
            input_ids=input_ids,
            ref_ids=ref_ids,
            voice_clone_prompt=prompt_dict,
            languages=[language],
            non_streaming_mode=non_streaming_mode,
            **gen_kwargs,
        )
    )

    def decode_codes():
        codes_for_decode = []
        for i, codes in enumerate(talker_codes_list):
            ref_code = prompt_dict.get("ref_code", [None])[i]
            if ref_code is not None:
                codes_for_decode.append(torch.cat([ref_code.to(codes.device), codes], dim=0))
            else:
                codes_for_decode.append(codes)

        wavs_all, fs = tts.model.speech_tokenizer.decode(
            [{"audio_codes": codes} for codes in codes_for_decode]
        )

        wavs_out = []
        for i, wav in enumerate(wavs_all):
            ref_code = prompt_dict.get("ref_code", [None])[i]
            if ref_code is not None:
                ref_len = int(ref_code.shape[0])
                total_len = int(codes_for_decode[i].shape[0])
                cut = int(ref_len / max(total_len, 1) * wav.shape[0])
                wavs_out.append(wav[cut:])
            else:
                wavs_out.append(wav)
        return wavs_out, fs

    (wavs, sr), decode_time = _timed(decode_codes)
    stats = FastTTSStats(
        ar_time=ar_time,
        decode_time=decode_time,
        speech_tokens=int(talker_codes_list[0].shape[0]),
        code_digest=hashlib.sha256(talker_codes_list[0].detach().cpu().numpy().tobytes()).hexdigest()[:16],
    )
    return wavs, sr, stats
