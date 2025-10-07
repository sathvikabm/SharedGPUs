# SharedGPUs

A practical notesheet on GPU inference: attention/KV-cache basics, scheduling layers, sharding patterns, MIG, and how requests flow from endpoint to silicon.

---

## Table of Contents
1. [Attention & Notation](#attention--notation)
2. [KV Cache](#kv-cache)
3. [Distributed KV (Dynamo KV Manager example)](#distributed-kv-dynamo-kv-manager-example)
4. [KAI Scheduler](#kai-scheduler)
5. [Schedulers for Inference (the four layers)](#schedulers-for-inference-the-four-layers)
6. [Sharding in Inference](#sharding-in-inference)
7. [MIG (Multi-Instance GPU)](#mig-multiinstance-gpu)
8. [The Path to GPU (Request Lifecycle)](#the-path-to-gpu-request-lifecycle)
9. [Highlights & Role Separation](#highlights--role-separation)
10. [Appendix: Quick Glossary & Notes](#appendix-quick-glossary--notes)

---

## Attention & Notation

Let:
- `x` = embedding vector  
- `Q = Wq · x` → **Query** for the new token in decoder steps (vector)  
- `K = Wk · x` → **Key** matrix from previous context that the model should attend (matrix)  
- `V = Wv · x` → **Value** matrix representing the content of previous context (matrix)

### Masked Multi-Head Self-Attention (decoder-style)
- An attention head has 3 weight matrices: **Wq, Wk, Wv**.  
- These transform inputs into **Q/K/V**; attention is computed, and the output is added back to the token’s representation (residual).  
- Cost grows ~quadratically with context length.

Token-by-token evolution (decoder):
K1 * V1 * Q1 = A1
(K1(cache) K2(new)) * (V1(cached) V2(new)) * Q2 = A2
(K1 K2(cached) K3(new)) * (V1 V2(cached) V3(new)) * Q3 = A3


---

## KV Cache

- Previous K/V **do not change** → we **cache** them.  
- Compute KV for the first token, **cache it**, reuse for the second, and so on.  
- Longer context ⇒ more memory pressure for the cache.  
- Benefits: **memory locality** and **faster next-token generation** (avoid recomputing past K/V).  
- Open question (to reason about explicitly): **“Does it have relation with the first token generation?”**  
  - Yes: the first token’s K/V become part of the persistent cache used by all subsequent tokens.

### Popular cache-size/speed optimizations
- **Group-Query Attention (GQA):** preserve all query heads, use **fewer** K/V heads (reduces KV size).  
- **Multi-Query Attention (MQA):** most aggressive—preserve **all query heads**, **single shared** K/V per group (big KV savings).  
- **MLA (Multi-Latent Attention, e.g., DeepSeek):** projects keys/values across heads into a **latent** representation that is expanded at inference (compression + speed).

---

## Distributed KV (Dynamo KV Manager example)

> *If inference is distributed, what happens to KV cache (multi-user / multi-node)?*

**Dynamo KV Manager** (as an example with vLLM and friends) — a lightweight KV offload/orchestration layer so you don’t have to recompute KV:

**Key features (retaining original phrasing):**
- `async_get` and `async_put`
- Support both **CPU offloading** and **SSD offloading** (this avoids KV recomputations)
- **No invade to GPU memory** (keeps VRAM free for active work)
- Transparent underlying **data indexing and layout**
- **Easy-to-use APIs**
- **Remote offloading** (fetch KV from elsewhere when routing)

---

## KAI Scheduler

- **GPU sharing**, **Fractional GPU** support.  
- **Run:ai Reservation Namespace** gets created when **KAI** is installed (resource accounting, quotas).

<img width="621" height="309" alt="kai" src="https://github.com/user-attachments/assets/d6057ea5-c1d7-407d-a8f0-33c1f6e747f9" />

High-level: KAI (formerly CHI) is a **Kubernetes-native GPU-aware scheduler** that understands MIG/MPS, priorities, topology, and gang scheduling.

---

## Schedulers for Inference (the four layers)

1) **Cluster-level (placement/admission)**  
   Decides **which node/GPU(s)** run your pod and **when**.  
   Think **Kubernetes + KAI**. Handles queues, priority/preemption, **topology-aware placement** (pick NVLink-connected GPUs), **gang scheduling** for multi-GPU jobs, and **fractional GPUs**.

2) **Service-level (request scheduling)**  
   Your inference server (e.g., **Triton**) **batches**, orders, and routes requests to model instances.  
   Home of **dynamic batching** and **sequence batching** to balance throughput vs latency.

3) **GPU runtime-level (sharing & concurrency)**  
   **MIG** carves a big GPU into isolated slices; **MPS** lets multiple processes share a GPU context concurrently; **time-slicing** is the blunt instrument.  
   The cluster scheduler must understand these to avoid noisy neighbors.

4) **Hardware-level (on-GPU)**  
   SM/warp scheduling on the card itself. You don’t control it directly; you influence it via batch sizes, kernels, and concurrency.

---

## Sharding in Inference

1) **Tensor/model sharding (intra-model)**  
   Split weights across GPUs (tensor/pipeline parallel). The cluster scheduler must **gang-schedule** GPUs with the **right topology** so NCCL links stay fast.

2) **KV-cache sharding (LLMs)**  
   Split/replicate cache across GPUs/nodes to keep **decode** fast; the scheduler must keep shards **co-located and stable**. (Vendors are adding **LLM-aware routing/scheduling**.)

3) **Request sharding (inter-request)**  
   Route different users/batches to different **model instances** or **MIG slices**. This is **Triton instances + cluster queueing** working together.

---

## MIG (Multi-Instance GPU)

- **What to use it for (original points retained):**  
  1) **Noisy-neighbor kill-switch:** isolate tenants or models  
  2) **Right-sizing:** run lots of small/medium models (or **LLM decode** workers) on one card at **high occupancy**

- **What it is:**  
  Hard-partitions one physical GPU into **isolated GPU instances** (each with its own **SMs, L2 slice, HBM partition, copy engines, BAR space, error isolation**).

- **Notes:**  
  - Great for multi-tenant predictability; less ideal for **tensor/pipeline parallel** where full-GPU bandwidth and peer links matter.  
  - Common pattern: full GPU (or big slice) for **prefill**, multiple smaller slices for **decode**.

---

## The Path to GPU (Request Lifecycle)

1) **Client hits endpoint** (KServe/Triton/your gateway).

2) **Service scheduler (Triton)** briefly holds the request to form a batch (`max_queue_delay_microseconds`) and feeds a **model instance**.  
   → Huge throughput gains on **stateless** models.

3) **Cluster scheduler (KAI/Run:ai)** ensures the pod was placed on the right **node/GPU set** (e.g., 4× GPUs on the **same NVLink island**), honors **priority**, and can **preempt** lower-priority jobs if needed.

4) **GPU runtime executes kernels**; with **MPS** or carved **MIG** instances, multiple jobs can share without thrashing.

---

## Highlights & Role Separation

1) **KAI = placement & admission**  
   Kubernetes-native GPU scheduler: **queues, priorities, gang scheduling, topology-aware placement, fractional GPUs/MIG**.  
   Think: **“who gets which GPUs, and on what nodes.”**

2) **Dynamo = distributed inference control plane**  
   Engine-agnostic orchestration: **prefill vs decode disaggregation**, **KV-cache–aware routing/transfer**, dynamic **request routing** across a fleet; integrates with **vLLM / TensorRT-LLM / SGLang**.  
   Think: **“how tokens move and where each phase runs to hit latency/throughput targets.”**

3) **Engines (vLLM, TensorRT-LLM, etc.) = kernel/runtime**  
   Execute the model, manage attention kernels (e.g., **PagedAttention**), caching, **tensor/pipeline parallel**—Dynamo plugs into them, not replaces them.

4) **Triton (legacy position) vs Dynamo**  
   **Triton** = model server with **batching**.  
   **Dynamo** = next-gen **distributed serving** layer for LLMs (explicitly built for **prefill/decode disaggregation** and **cross-cluster routing**).  
   → **Dynamo as the successor path for large-scale reasoning workloads.**

**One-liners:**  
- **KAI/Run:ai** = “**reserve** the right silicon, on the right boxes, at the right time.”  
- **Dynamo** = “**drive token traffic** through that silicon intelligently (prefill/decode split, KV routing) so users get low latency and you get high occupancy.”  
- **vLLM/TRT-LLM** = “**do the math fast**.”  
- **MIG** = “**hard-partition** the GPU for isolation and predictable performance.”

---

## Appendix: Quick Glossary & Notes

- **Dynamic batching (Triton):** Combines incoming requests within a short timeout to increase GPU utilization.  
- **Sequence batching (Triton):** Maintains per-session ordering/state for conversational models.  
- **Gang scheduling:** All required GPUs for a job are allocated **together** or not at all.  
- **Topology-aware placement:** Prefer GPUs that share **NVLink / NVSwitch** for multi-GPU jobs.  
- **MPS (Multi-Process Service):** NVIDIA feature allowing multiple processes to share a GPU context concurrently (throughput up, isolation down vs MIG).  
- **Time-slicing:** Context switches share a GPU over time; simplest but worst tail-latency under load.  
- **NCCL:** Collective comms library; sensitive to topology for tensor/pipeline parallel.

---

