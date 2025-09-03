import torch
from typing import Optional
import time

# q = torch.rand((1, 32, 1, 128), dtype=torch.float16, device="cuda:0")
# k = torch.rand((1, 32, 4528, 128), dtype=torch.float16, device="cpu")
# v = torch.rand((1, 32, 4528, 128), dtype=torch.float16, device="cpu")

def sdpa_attention_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    is_causal: Optional[bool] = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    sdpa_kwargs = {}
    sdpa_kwargs = {"enable_gqa": True}

    if attention_mask is not None and attention_mask.ndim == 4:
        attention_mask = attention_mask[:, :, :, : key.shape[-2]]

    # SDPA with memory-efficient backend is bugged with non-contiguous inputs and custom attn_mask for some torch versions
    # Reference: https://github.com/pytorch/pytorch/issues/112577.
    query = query.contiguous()
    key = key.contiguous()
    value = value.contiguous()

    # We dispatch to SDPA's Flash Attention or Efficient kernels via this `is_causal` if statement instead of an inline conditional assignment
    # in SDPA to support both torch.compile's dynamic shapes and full graph options. An inline conditional prevents dynamic shapes from compiling.
    # Note that it is important to check first for the shape, otherwise compile will fail with `argument 'is_causal' must be bool, not SymBool`
    if is_causal is None:
        # The last condition is for encoder (decoder) models which specify this by passing their own `is_causal` flag
        # This is mainly due to those models having mixed implementations for encoder, decoder, and encoder-decoder attns
        is_causal = query.shape[2] > 1 and attention_mask is None and getattr(module, "is_causal", True)

    # Shapes (e.g. query.shape[2]) are tensors during jit tracing, resulting in `is_causal` being a tensor.
    # We convert it to a bool for the SDPA kernel that only accepts bools.
    if torch.jit.is_tracing() and isinstance(is_causal, torch.Tensor):
        is_causal = is_causal.item()

    attn_output = torch.nn.functional.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attention_mask,
        dropout_p=dropout,
        scale=scaling,
        is_causal=is_causal,
        **sdpa_kwargs,
    )
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, None


# def inference_cpu(q, k, v):
#     q = q.to("cpu")
#     attn_output, _ = sdpa_attention_forward(
#         q,
#         k,
#         v,
#         None,
#         dropout=0.0,
#         scaling=128**-0.5,
#     )
#     attn_output = attn_output.to("cuda:0")
#     return attn_output

# def inference_cuda(q, k, v):
#     k = k.to("cuda:0")
#     v = v.to("cuda:0")
#     attn_output, _ = sdpa_attention_forward(
#         q,
#         k,
#         v,
#         None,
#         dropout=0.0,
#         scaling=128**-0.5,
#     )
#     return attn_output

# with torch.inference_mode():
#     for i in range(4):
#         torch.cuda.empty_cache()
#         st = time.time()
#         o1 = inference_cpu(q, k, v)
#         end = time.time()
#         print(f"CPU cal: {end - st} s")
        
#         q = q.to("cuda:0")
#         torch.cuda.empty_cache()
#         st = time.time()
#         o2 = inference_cuda(q, k, v)
#         end = time.time()
#         print(f"GPU cal: {end - st} s")
# print(o1)
# print(o2)


# q = torch.rand((1, 32, 1, 128), dtype=torch.float16, device="cuda:0")
# k = torch.rand((1, 4, 1, 128), dtype=torch.float16, device="cuda:0")
# v = torch.rand((1, 4, 1, 128), dtype=torch.float16, device="cuda:0")
# with torch.inference_mode():
#     for i in range(4):
#         torch.cuda.empty_cache()
#         st = time.time()
#         qkv = torch.cat((q,k,v), dim=1)
#         qkv = qkv.to("cpu")
#         cq, ck, cv = torch.split(qkv, [32, 4, 4], dim=1)
#         end = time.time()
#         print(f"Option1: {end - st} s")
        
#         torch.cuda.empty_cache()
#         st = time.time()
#         q = q.to("cpu")
#         k = k.to("cpu")
#         v = v.to("cpu")
#         end = time.time()
#         print(f"Option2: {end - st} s")

from rkv.offload_modeling import Offload_KVCache
from transformers import AutoConfig
import math

config = AutoConfig.from_pretrained("/mnt/disk1/QuixiAI-Qwen3-30B-A3B-AWQ")
# config = AutoConfig.from_pretrained("/mnt/disk1/Qwen3-8B")
kv_head = config.num_key_value_heads
device = "cuda:0"
with torch.inference_mode():
    for i in range(1):
        test_KV = Offload_KVCache(config, max_length=32768, sparse_budget=4528, chunk_size=8)
        seq_len = 4520
        # test_KV = Offload_KVCache(config, max_length=1024*3, sparse_budget=1024, chunk_size=8)
        # seq_len = 73
        for i in range(config.num_hidden_layers):
            new_k = torch.rand((1, kv_head, seq_len, 128), dtype=torch.float16, device=device)
            new_v = torch.rand((1, kv_head, seq_len, 128), dtype=torch.float16, device=device)
            new_k = new_k.to("cpu")
            new_v = new_v.to("cpu")
            test_KV.prefill_update_kv(new_k, new_v, i, device=device)

        for step in range(50):
            for layer_idx in range(1):
                key_states = torch.rand((1, kv_head, 1, 128), dtype=torch.float16, device=device)
                value_states = torch.rand((1, kv_head, 1, 128), dtype=torch.float16, device=device)
                query_states = torch.rand((1, 32, 1, 128), dtype=torch.float16, device=device)
                
                st = time.time()
                key_chunk_gpu = test_KV.decode_update_k_chunk(key_states, layer_idx)
                st1 = time.time()
                
                if test_KV.ctx_len <= test_KV.sparse_budget:
                    # No need to select topk chunks
                    chunks_idx = None
                else:
                    grouped_query_states = query_states.view((1, kv_head, -1, 1, 128)).mean(-3)
                    gqa_score = torch.matmul(grouped_query_states, key_chunk_gpu.transpose(-1, -2)) / math.sqrt(config.head_dim)
                    chunks_idx = torch.topk(gqa_score, test_KV.selected_chunks, dim=-1).indices
                    chunks_idx = chunks_idx.to("cpu")
                # qkv and topk_index need to move to CPU
                # query_states = query_states.to("cpu")
                key_states = key_states.to("cpu")
                value_states = value_states.to("cpu")
                st2 = time.time()
                k_cache_cpu, v_cache_cpu = test_KV.decode_update_kv_cpu(key_states, value_states,
                                                                        chunks_idx, layer_idx)
                
                st3 = time.time()
                query_states = query_states.to("cuda:0")
                k_cache_cpu = k_cache_cpu.to("cuda:0")
                v_cache_cpu = v_cache_cpu.to("cuda:0")
                # tmp_kv = torch.cat((k_cache_cpu, v_cache_cpu), dim=1)
                # tmp_kv = tmp_kv.to(device)
                # k_cache_cpu, v_cache_cpu = torch.split(tmp_kv, [kv_head, kv_head], dim=1)
                st4 = time.time()
                attn_output, _ = sdpa_attention_forward(
                    query_states,
                    k_cache_cpu,
                    v_cache_cpu,
                    None,
                    dropout=0.0,
                    scaling=128**-0.5,
                )
                st5 = time.time()
                attn_output = attn_output.to(device)
                end = time.time()
                if test_KV.ctx_len > test_KV.sparse_budget:
                    print(layer_idx, test_KV.ctx_len, chunks_idx is None, end - st)
                # print(st1 - st, st2 - st1, st3 - st2, st4 - st3, st5 - st4)
