from mpmath import residual
import torch
import torch.nn as nn
from typing import List, Optional, Tuple, Union, Callable
from transformers.utils import logging, TransformersKwargs
from transformers.processing_utils import Unpack
from transformers.models.llama.modeling_llama import (
    apply_rotary_pos_emb,
    eager_attention_forward,
)
from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.modeling_outputs import CausalLMOutputWithPast, BaseModelOutputWithPast, MoeModelOutputWithPast
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
import math
from transformers.integrations.sdpa_attention import sdpa_attention_forward
import time


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def append_kv_cache(cache_k, cache_v, key_states, value_states):
    new_size = (cache_k.size(0),
                cache_k.size(1),
                cache_k.size(2) + key_states.size(2),
                cache_k.size(3))
    new_cache_k = cache_k.as_strided(new_size, cache_k.stride(), storage_offset=0)
    new_cache_k[:, :, cache_k.size(2):cache_k.size(2) + key_states.size(2), :] = key_states
    new_cache_v = cache_v.as_strided(new_size, cache_v.stride(), storage_offset=0)
    new_cache_v[:, :, cache_v.size(2):cache_v.size(2) + key_states.size(2), :] = value_states
    return new_cache_k, new_cache_v


def append_k_chunk(chunks_k, key_chunk):
    new_size = (chunks_k.size(0),
                chunks_k.size(1),
                chunks_k.size(2) + key_chunk.size(2),
                chunks_k.size(3))
    new_chunk_k = chunks_k.as_strided(new_size, chunks_k.stride(), storage_offset=0)
    new_chunk_k[:, :, chunks_k.size(2):chunks_k.size(2) + key_chunk.size(2), :] = key_chunk
    return new_chunk_k


class Offload_KVCache:
    def __init__(self,
                 config,
                 batch_size=1,
                 max_length=32*1024,
                 dtype=torch.float16,
                 sparse_budget=8*1024,
                 chunk_size=8) -> None:
        self.config = config
        self.batch_size = batch_size
        self.max_length = max_length
        self.dtype = dtype
        if hasattr(config, "head_dim"):
            self.head_dim = config.head_dim
        else:
            self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.ctx_len = 0 # used for case in which %chunk_size != 0
        
        self.sparse_budget = sparse_budget
        self.chunk_size = chunk_size
        assert max_length % chunk_size == 0 and sparse_budget % chunk_size == 0, "max_length % chunk_size and sparse_budget % chunk_size should be 0"
        self.chunks = max_length // chunk_size
        self.selected_chunks = sparse_budget // chunk_size
        
        # initiate CPU KV cache buffer
        self.k_cache_cpu = []
        self.v_cache_cpu = []
        for _ in range(config.num_hidden_layers):
            key_cache_cpu_storage = torch.empty(batch_size, self.num_key_value_heads,
                                                max_length, self.head_dim,
                                                dtype=dtype, device="cpu")
            value_cache_cpu_storage = torch.empty(batch_size, self.num_key_value_heads,
                                                  max_length, self.head_dim,
                                                  dtype=dtype, device="cpu")

            key_cache_cpu = key_cache_cpu_storage.as_strided((batch_size, self.num_key_value_heads,
                                                              0, self.head_dim),
                                                             key_cache_cpu_storage.stride(),
                                                             storage_offset=0)
            value_cache_cpu = value_cache_cpu_storage.as_strided((batch_size, self.num_key_value_heads,
                                                                  0, self.head_dim),
                                                                 value_cache_cpu_storage.stride(),
                                                                 storage_offset=0)
            self.k_cache_cpu.append(key_cache_cpu)
            self.v_cache_cpu.append(value_cache_cpu)
        
        # placeholder for GPU K cache chunks buffer
        self.k_chunks_gpu = [None] * config.num_hidden_layers

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        return self.ctx_len

    def prefill_update_kv(self,
                          new_k_cache, # cpu
                          new_v_cache, # cpu
                          layer_idx,
                          device):
        seq_len = new_k_cache.shape[2]
        assert seq_len <= self.sparse_budget, "Currently only consider short input and long output case"
        if layer_idx == 0:
            self.ctx_len += seq_len

        # update CPU buffer
        k_cache_cpu = self.k_cache_cpu[layer_idx]
        v_cache_cpu = self.v_cache_cpu[layer_idx]
        k_cache_cpu, v_cache_cpu = append_kv_cache(k_cache_cpu, v_cache_cpu,
                                                   new_k_cache, new_v_cache)
        self.k_cache_cpu[layer_idx] = k_cache_cpu
        self.v_cache_cpu[layer_idx] = v_cache_cpu
        
        # initiate GPU buffer and update
        key_chunk_gpu_storage = torch.empty(self.batch_size, self.num_key_value_heads,
                                            self.chunks, self.head_dim,
                                            dtype=self.dtype, device=device) # consider several GPUs
        key_chunk_gpu = key_chunk_gpu_storage.as_strided((self.batch_size, self.num_key_value_heads,
                                                          0, self.head_dim),
                                                         key_chunk_gpu_storage.stride(),
                                                         storage_offset=0)
        divide_len = (self.ctx_len // self.chunk_size) * self.chunk_size
        divide_key = k_cache_cpu[:, :, :divide_len, :].to(device)
        divide_key = divide_key.view(self.batch_size, self.num_key_value_heads,
                                     divide_len // self.chunk_size, self.chunk_size, self.head_dim)
        divide_key = divide_key.mean(dim=3)
        key_chunk_gpu = append_k_chunk(key_chunk_gpu, divide_key)
        
        if self.ctx_len % self.chunk_size != 0:
            residual_key = k_cache_cpu[:, :, divide_len:, :].to(device)
            residual_key = residual_key.mean(dim=2, keepdim=True)
            key_chunk_gpu = append_k_chunk(key_chunk_gpu, residual_key)

        self.k_chunks_gpu[layer_idx] = key_chunk_gpu

    def decode_update_k_chunk(self,
                              new_k_cache, # gpu
                              layer_idx):
        seq_len = new_k_cache.shape[2]
        assert seq_len == 1, "Should be in decode precoss"
        if layer_idx == 0:
            self.ctx_len += seq_len
        assert self.ctx_len <= self.max_length, "Exceed max length"

        key_chunk_gpu = self.k_chunks_gpu[layer_idx]
        # last chunk need to attention
        if self.ctx_len % self.chunk_size == 1:
            # the new coming k_cache -> the new last one chunk
            key_chunk_gpu = append_k_chunk(key_chunk_gpu, new_k_cache)
        else:
            # the new coming k_cache + current last one chunk -> the new last one chunk
            previous_size = (self.ctx_len - 1) % self.chunk_size
            last_chunk = key_chunk_gpu[:, :, -1:, :]
            last_chunk = (last_chunk * previous_size + new_k_cache) / (previous_size + 1)
            key_chunk_gpu[:, :, -1:, :] = last_chunk
        self.k_chunks_gpu[layer_idx] = key_chunk_gpu
        return key_chunk_gpu

    def decode_update_kv_cpu(self,
                             new_k_cache, # cpu
                             new_v_cache, # cpu
                             chunks_idx, # cpu
                             layer_idx):
        k_cache_cpu = self.k_cache_cpu[layer_idx]
        v_cache_cpu = self.v_cache_cpu[layer_idx]
        k_cache_cpu, v_cache_cpu = append_kv_cache(k_cache_cpu, v_cache_cpu,
                                                   new_k_cache, new_v_cache)
        self.k_cache_cpu[layer_idx] = k_cache_cpu
        self.v_cache_cpu[layer_idx] = v_cache_cpu
        
        if chunks_idx is None:
            # context len is less than sparse_budget
            return k_cache_cpu, v_cache_cpu
        else:
            assert k_cache_cpu.shape[2] == self.ctx_len, "Wrong CPU KV cache"
            assert v_cache_cpu.shape[2] == self.ctx_len, "Wrong CPU KV cache"
            assert chunks_idx.shape[-1] == self.selected_chunks, "Wrong topk idx for KV cache"
            # input chunks_idx: [bsz, kv_head, 1, selected_chunks]
            # k_cache_cpu: [bsz, kv_head, ctx_len, head_dim]
            if self.ctx_len % self.chunk_size == 0:
                k_cache_cpu = k_cache_cpu.view(self.batch_size, self.num_key_value_heads,
                                               self.ctx_len // self.chunk_size, self.chunk_size, self.head_dim)
                k_cache_cpu = k_cache_cpu.gather(
                    dim=2,
                    index=chunks_idx.squeeze(2).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, self.chunk_size, self.head_dim)
                ).view(self.batch_size, self.num_key_value_heads, -1, self.head_dim)
                
                v_cache_cpu = v_cache_cpu.view(self.batch_size, self.num_key_value_heads,
                                               self.ctx_len // self.chunk_size, self.chunk_size, self.head_dim)
                v_cache_cpu = v_cache_cpu.gather(
                    dim=2,
                    index=chunks_idx.squeeze(2).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, self.chunk_size, self.head_dim)
                ).view(self.batch_size, self.num_key_value_heads, -1, self.head_dim)
            else:
                pad_num = self.chunk_size - self.ctx_len % self.chunk_size
                rm_pad = False
                k_cache_cpu = torch.nn.functional.pad(k_cache_cpu, (0, 0, 0, pad_num))
                k_cache_cpu = k_cache_cpu.view(self.batch_size, self.num_key_value_heads,
                                               self.ctx_len // self.chunk_size + 1, self.chunk_size, self.head_dim)
                k_cache_cpu = k_cache_cpu.gather(
                    dim=2,
                    index=chunks_idx.squeeze(2).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, self.chunk_size, self.head_dim)
                ).view(self.batch_size, self.num_key_value_heads, -1, self.head_dim)
                if torch.all(k_cache_cpu[0, 0, -pad_num:, 0] == 0):
                    # need to exclude padded value
                    k_cache_cpu = k_cache_cpu[:, :, :-pad_num, :]
                    rm_pad = True
                
                v_cache_cpu = torch.nn.functional.pad(v_cache_cpu, (0, 0, 0, pad_num))
                v_cache_cpu = v_cache_cpu.view(self.batch_size, self.num_key_value_heads,
                                               self.ctx_len // self.chunk_size + 1, self.chunk_size, self.head_dim)
                v_cache_cpu = v_cache_cpu.gather(
                    dim=2,
                    index=chunks_idx.squeeze(2).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, self.chunk_size, self.head_dim)
                ).view(self.batch_size, self.num_key_value_heads, -1, self.head_dim)
                if rm_pad:
                    # need to exclude padded value
                    v_cache_cpu = v_cache_cpu[:, :, :-pad_num, :]
            return k_cache_cpu, v_cache_cpu


logger = logging.get_logger(__name__)


def Qwen3Attention_offloadkv_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor],
    past_key_value: Optional[Cache] = None,
    cache_position: Optional[torch.LongTensor] = None,
    **kwargs: Unpack[FlashAttentionKwargs],
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    bsz, seq_len, _ = hidden_states.shape

    query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if seq_len > 1:
        # Prefill
        # SDP calculation on GPU
        attn_output, _ = sdpa_attention_forward(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,  # diff with Llama
            **kwargs,
        )
        
        # Update KV
        key_states = key_states.to("cpu")
        value_states = value_states.to("cpu")
        past_key_value.prefill_update_kv(key_states, value_states, self.layer_idx, query_states.device)
    else:
        # Decode
        # st1 = time.perf_counter()
        key_chunk_gpu = past_key_value.decode_update_k_chunk(key_states, self.layer_idx)
        # st2 = time.perf_counter()
        if past_key_value.ctx_len <= past_key_value.sparse_budget:
            # No need to select topk chunks
            chunks_idx = None
        else:
            grouped_query_states = query_states.view((bsz, -1, self.num_key_value_groups, 1, self.head_dim)).mean(-3)
            gqa_score = torch.matmul(grouped_query_states, key_chunk_gpu.transpose(-1, -2)) / math.sqrt(self.head_dim)
            chunks_idx = torch.topk(gqa_score, past_key_value.selected_chunks, dim=-1).indices
            chunks_idx = chunks_idx.to("cpu")
        # qkv and topk_index need to move to CPU
        # query_states = query_states.to("cpu") # sdpa on CPU too slow
        key_states = key_states.to("cpu")
        value_states = value_states.to("cpu")
        # st3 = time.perf_counter()
        k_cache_cpu, v_cache_cpu = past_key_value.decode_update_kv_cpu(key_states, value_states,
                                                                       chunks_idx, self.layer_idx)
        # cpu -> cuda:1 cause much more overhead than cuda:0
        query_states = query_states.to("cuda:0")
        k_cache_cpu = k_cache_cpu.to("cuda:0")
        v_cache_cpu = v_cache_cpu.to("cuda:0")
        # st4 = time.perf_counter()
        attn_output, _ = sdpa_attention_forward(
            self,
            query_states,
            k_cache_cpu,
            v_cache_cpu,
            None,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,  # diff with Llama
            **kwargs,
        )
        # st5 = time.perf_counter()
        attn_output = attn_output.to(hidden_states.device)
        # if self.layer_idx == 0:
        #     print(st5-st4, st4-st3, st3-st2, st2-st1)

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, None

def Qwen3Model_offloadkv_forward(
    self,
    input_ids: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Cache] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    use_cache: Optional[bool] = None,
    cache_position: Optional[torch.LongTensor] = None,
    **kwargs: Unpack[TransformersKwargs],
) -> BaseModelOutputWithPast:
    if (input_ids is None) ^ (inputs_embeds is not None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)

    if use_cache and not isinstance(past_key_values, Offload_KVCache):
        past_key_values = Offload_KVCache(self.config,
                                          max_length=self.config.max_support_length,
                                          sparse_budget=self.config.sparse_budget,
                                          chunk_size=self.config.chunk_size)

    if cache_position is None:
        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        cache_position = torch.arange(
            past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
        )

    if position_ids is None:
        position_ids = cache_position.unsqueeze(0)

    # # It may already have been prepared by e.g. `generate`
    # if not isinstance(causal_mask_mapping := attention_mask, dict):
    #     # Prepare mask arguments
    #     mask_kwargs = {
    #         "config": self.config,
    #         "input_embeds": inputs_embeds,
    #         "attention_mask": attention_mask,
    #         "cache_position": cache_position,
    #         "past_key_values": past_key_values,
    #         "position_ids": position_ids,
    #     }
    #     # Create the masks
    #     causal_mask_mapping = {
    #         "full_attention": create_causal_mask(**mask_kwargs),
    #     }
    #     # The sliding window alternating layers are not always activated depending on the config
    #     if self.has_sliding_layers:
    #         causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)

    hidden_states = inputs_embeds

    # create position embeddings to be shared across the decoder layers
    position_embeddings = self.rotary_emb(hidden_states, position_ids)

    for decoder_layer in self.layers[: self.config.num_hidden_layers]:
        hidden_states = decoder_layer(
            hidden_states,
            # attention_mask=causal_mask_mapping[decoder_layer.attention_type],
            attention_mask=None,
            position_ids=position_ids,
            past_key_value=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )

    hidden_states = self.norm(hidden_states)
    return BaseModelOutputWithPast(
        last_hidden_state=hidden_states,
        past_key_values=past_key_values if use_cache else None,
    )


def Qwen3MoeModel_offloadkv_forward(
    self,
    input_ids: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Cache] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    use_cache: Optional[bool] = None,
    cache_position: Optional[torch.LongTensor] = None,
    **kwargs: Unpack[TransformersKwargs],
) -> MoeModelOutputWithPast:
    if (input_ids is None) ^ (inputs_embeds is not None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

    if use_cache and not isinstance(past_key_values, Offload_KVCache):
        past_key_values = Offload_KVCache(self.config,
                                          max_length=self.config.max_support_length,
                                          sparse_budget=self.config.sparse_budget,
                                          chunk_size=self.config.chunk_size)

    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)

    if cache_position is None:
        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        cache_position = torch.arange(
            past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
        )
    if position_ids is None:
        position_ids = cache_position.unsqueeze(0)

    # mask_function = create_causal_mask if self.config.sliding_window is None else create_sliding_window_causal_mask
    # causal_mask = mask_function(
    #     config=self.config,
    #     input_embeds=inputs_embeds,
    #     attention_mask=attention_mask,
    #     cache_position=cache_position,
    #     past_key_values=past_key_values,
    #     position_ids=position_ids,
    # )

    hidden_states = inputs_embeds

    # create position embeddings to be shared across the decoder layers
    position_embeddings = self.rotary_emb(hidden_states, position_ids)

    for decoder_layer in self.layers[: self.config.num_hidden_layers]:
        hidden_states = decoder_layer(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=None,
            position_ids=position_ids,
            past_key_value=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )

    hidden_states = self.norm(hidden_states)

    return MoeModelOutputWithPast(  # only diff with Mistral is the output type, we need MoE
        last_hidden_state=hidden_states,
        past_key_values=past_key_values,
    )
