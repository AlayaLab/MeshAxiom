# ROCm geometry smoke test and low-VRAM scheduling

MeshAxiom's geometry workers use PyTorch's `cuda` device and CUDA Graph APIs; those API names are also used by ROCm PyTorch. This is a **single-device feasibility result**, not a blanket ROCm support or performance guarantee. Material/texture and superresolution were not tested.

## Tested configuration (2026-12-01)

- AMD Radeon AI PRO R9700 (gfx1201, 32 GB physical VRAM); `HIP_VISIBLE_DEVICES=0` selected this card on the test host, not its 2 GB integrated GPU. Always check the visible device's architecture and memory on your own host.
- Linux, Python 3.12, PyTorch `2.11.0+rocm7.2`, torchvision `0.26.0+rocm7.2`, Transformers `4.57.3`; installed the ROCm torchvision wheel from `https://download.pytorch.org/whl/rocm7.2`. The geometry extra in `pyproject.toml` currently pins a *different* torch/torchvision series; the smoke-test environment installed the non-torch dependencies separately and used a locally provisioned ROCm PyTorch environment. It is not a standalone installation recipe.
- MeshAxiom-Base model revision `5cdbbcdc9282af43d6b7c49d0b4ec444e5215afd` with the 250K vertex, 11K topology and 30K VAE EMA checkpoints. The local config pointed at the downloaded files; `meshaxiom doctor --operation geometry --verify-hashes --runtime-check` returned `ready`.
- `examples/reference.png`, `--background keep`, `--face-budget 4000`, Exact backend. The sequential-mode CLI completed in a bounded user service (92.4 s service runtime, 11.1G reported host-memory peak; GPU peak VRAM was not recorded). The resulting mesh had 2,408 vertices and 4,622 faces; OBJ/GLB/NPZ files were reloaded/checked and their SHA-256 values matched the earlier isolated sequential-runner result (observed GLB SHA-256 `bcb897b43a63ba3a21bfe91185983eaa3fc028983674fa73c6d1bdc9f02dc6de`). This is an identification hash, not a portability/identity guarantee across software stacks. The mesh was **not watertight** (342 boundary edges, 4 degenerate faces). A 4K request conditions the generator; it is not a strict face cap. Neither geometric fidelity nor physics-readiness was established by this smoke test.
- The repository suite with this change passed `125 passed, 13 subtests passed`; this includes CPU scheduling/error-contract tests in addition to the single real R9700 generation, not broad GPU coverage.

## Release one geometry worker before loading the next

The default `runtime.geometry_worker_residency` is `"resident"`: keep vertex and topology workers loaded for throughput across requests. On the test R9700, the vertex stage completed, but topology model loading/deepcopy ran out of VRAM while the vertex worker remained resident. Set the following in a **local copy** of the downloaded model config:

```json
{
  "runtime": {
    "geometry_worker_residency": "sequential"
  }
}
```

This is a fragment to merge into the existing config, **not** a complete model config. In sequential mode, the pipeline closes any previous topology worker before vertex, then closes vertex after its on-disk output is complete and before starting topology. It keeps the same weights, Exact sampler and output contract. The trade-off is checkpoint reload/graph capture on subsequent requests. It does not guarantee that each individual stage fits every GPU. The exact end-to-end CLI invocation used the local config with this option:

```bash
HIP_VISIBLE_DEVICES=0 meshaxiom generate \
  --config /path/to/local-config.json \
  --image examples/reference.png --background keep \
  --face-budget 4000 --output /path/to/new-empty-output
```

A host memory-cgroup limit also killed an earlier attempt during checkpoint loading; the successful test ran in a bounded user service with sufficient host-memory allowance. Host OOM and device VRAM OOM are different failures. PyTorch's `cuda:0` name on ROCm does **not** mean an NVIDIA GPU is required.

Do not upload model files or local output artifacts to a pull request. A single image on one GPU does not demonstrate material generation, other ROCm versions, larger budgets, model quality, or peak VRAM across workloads.
