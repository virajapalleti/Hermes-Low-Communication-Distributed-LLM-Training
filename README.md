# Hermes

Distributed LLM training across heterogeneous hardware over commodity networks.

Train a language model using your NVIDIA workstation **and** your MacBook **and** a CPU-only server — all connected over WiFi. No InfiniBand. No homogeneous cluster. No coordinator.

Hermes implements [DiLoCo](https://arxiv.org/abs/2311.08105) and [SparseLoCo](https://arxiv.org/abs/2405.06626) to reduce communication by up to **16,000x** compared to standard data-parallel training.

---

## How It Works

Instead of synchronizing gradients every step (like PyTorch DDP), Hermes lets each node train independently for **H steps**, then exchanges only the **top-k%** of accumulated parameter changes.

| Method              | Communication vs DDP |
| ------------------- | -------------------- |
| DiLoCo (H=100)      | 100x less            |
| + SparseLoCo (k=1%) | ~10,000x less        |
| + fp16 values       | ~13,000x less        |

### Two Key Contributions

**1. GPU-Fused Compression Pipeline**

The standard SparseLoCo approach copies the full tensor to CPU, runs top-k selection there, then packs bytes — three unnecessary copies and two domain transitions. Hermes replaces this with custom CUDA kernels that do everything on-GPU:

- **K1**: Error buffer accumulation + per-block absolute max (shared-memory reduction)
- **K2**: 256-bin histogram for threshold finding
- **K3**: Warp-ballot stream compaction — one `atomicAdd` per warp, not per element
- **K4**: Scatter-add on receive side — sparse update applied directly to GPU parameters

Result: the CPU only calls `send()` on the already-packed sparse slice (~1% of model size). Estimated **~45x speedup** over the CPU path for 100M parameter models.

**2. Heterogeneity-Aware Data Sharding**

Each node detects its compute capacity from hardware counters (SM count for CUDA, perf-core count for Apple Silicon, logical cores for CPU), broadcasts via one ring all-reduce round, and independently derives a proportional data partition + scaled batch size. No coordinator needed — every node computes the same plan deterministically.

Example for a 2-node cluster:

| Node   | Hardware      | Corpus Share | Batch Size |
| ------ | ------------- | ------------ | ---------- |
| Rank 0 | A100 (108 SM) | 86%          | 55         |
| Rank 1 | 8-core CPU    | 14%          | 9          |

---

## Architecture

```
Machine A (rank 0)                    Machine B (rank 1)
┌─────────────────────┐              ┌─────────────────────┐
│  Python Training    │              │  Python Training    │
│  (MLX Backend)      │              │  (CUDA Backend)     │
│         │           │              │         │           │
│    HMBR Socket      │              │    HMBR Socket      │
│         │           │              │         │           │
│  Go Transport       │◄────TCP────►│  Go Transport       │
│  Daemon             │  Ring AR     │  Daemon             │
└─────────────────────┘              └─────────────────────┘
```

Each node runs two processes:

- **Python training process** — runs the model, handles compression
- **Go transport daemon** (`hermes-transport`) — manages peers, runs ring all-reduce over TCP

Peer discovery is automatic via mDNS on local networks. For cross-network setups, provide a CSV peer list.

### Backend Support

| Backend | Hardware                    | GPU Compression                            |
| ------- | --------------------------- | ------------------------------------------ |
| MLX     | Apple Silicon (M1/M2/M3/M4) | Not yet (unified memory makes copies free) |
| PyTorch | CUDA / MPS / CPU            | Yes (CUDA only)                            |
| NumPy   | Any CPU                     | No                                         |

Backend is auto-detected at startup: MLX → PyTorch → NumPy.

---

## Quick Start

### Smoke Test (single machine, 2 processes)

```bash
python smoke_test.py
```

Starts two local transport daemons and verifies ring all-reduce produces correct averages.

### Two-Laptop Demo

Train a 2M parameter character-level MLP on TinyShakespeare across two machines:

**Machine A:**

```bash
python two_laptop_demo.py --rank 0 --world-size 2
```

**Machine B:**

```bash
python two_laptop_demo.py --rank 1 --world-size 2
```

Nodes find each other via mDNS. Expected results:

| Config            | Final Loss | Bandwidth vs DDP |
| ----------------- | ---------- | ---------------- |
| Single node       | ~1.5       | 1x               |
| DiLoCo (H=100)    | ~1.6       | 0.01x            |
| SparseLoCo (k=1%) | ~1.7       | 0.0003x          |

---

## Wire Protocol

The Go daemons communicate using **HMRS** (Hermes Ring Sync) with a 17-byte header:

| Field          | Size    | Description     |
| -------------- | ------- | --------------- |
| Magic          | 4 bytes | `HMRS`          |
| Type           | 1 byte  | Message type    |
| Sequence       | 4 bytes | Sequence number |
| Payload length | 8 bytes | Payload size    |

Connection management: exponential backoff (1s–30s), heartbeats every 5s.

---

## Known Limitations

- **16M parameter ceiling for exact sparse averaging** — float32 can only represent int32 indices exactly up to 2^24. Larger models need a proper sparse all-reduce protocol that unions indices.
- **mDNS is LAN-only** — internet-wide training would need a signaling server or NAT traversal.
- **GPU compression is CUDA-only** — Metal compute shader port for MLX is future work (though Apple Silicon's unified memory means the wins would be compute-time, not copy-time).
- **No empirical sharding benchmarks yet** — the sharding protocol is validated for correctness but not benchmarked against equal-split baselines on real hardware.

---

## Citation

```bibtex
@article{hermes2026,
  title={Hermes: Low-Communication Distributed Training of Language Models
         Across Heterogeneous Hardware with GPU-Fused Gradient Compression},
  author={Avani Agarwal, Viraja Palleti and Manan Raina Kumar},
  year={2026}
}
```

## References

- [DiLoCo](https://arxiv.org/abs/2311.08105) — Douillard et al., 2023
- [SparseLoCo](https://arxiv.org/abs/2405.06626) — Bornschein et al., 2024

---

## License

[Add your license here]
