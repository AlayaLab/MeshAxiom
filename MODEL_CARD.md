# MeshAxiom-Base model card

[MeshAxiom: An Agent-Native 3D Foundation Stack for Programmable Worlds](https://arxiv.org/abs/2611.36484).

The current recipe is vertex EMA 250K, topology EMA 11K, topology VAE EMA
30K. Inference uses Sho Kuno's Exact implementation with the same tensors,
MBR8, 20 DPM++2M steps, and topology CFG 3. Material generation is independent.

## Relationship to Nexus

MeshAxiom-Base's geometry pipeline is a paper-based reimplementation of the two-stage vertex and topology diffusion framework in [Nexus](https://arxiv.org/abs/2607.13563). MeshAxiom builds on this foundation with Exact inference acceleration, agent/tool interfaces, and downstream 3D workflows. We thank the Nexus authors for their foundational work.

## Checkpoint identities

These are the final inference-only file identities, after metadata branding.
They exclude optimizer, raw non-EMA model weights, training RNG and training data.

| Component | Step | Tensors | Bytes | SHA256 |
| --- | ---: | ---: | ---: | --- |
| Vertex | 250000 | 955 | 11235426186 | `93fa2d8e271d426549df11b8ee83c66626c833882786fdb53efd88ad7a76efa6` |
| Topology | 11000 | 830 | 9423466261 | `f31b659ebb6e50b613954bb5f46cd96f3834d81e161064f87d2bb1b6dcff327e` |
| VAE | 30000 | 343 | 446157647 | `7d6833425af71e923756d2ebdb2863e704857bffb8b365ab0c2f5ec3bfb6f4bd` |

The inference exports preserve the original EMA keys, shapes, dtypes and values. [Weight manifest](deploy/huggingface/model/WEIGHTS.json)

## Input and output

Both geometry stages use the same prepared 512×512 RGB-on-black image. Face
requests are generation conditions, not forced triangle counts. Native raw faces
are preserved; only export winding is adjusted. OBJ/JSON are Z-up and GLB has an
explicit Y-up scene transform. Meshes may contain open boundaries or degenerate
faces; counts and audits are reported rather than silently repaired.

## Image backbone and external models

The vertex and topology checkpoints each contain 415 frozen DINOv3 backbone
tensors. These are external pretrained tensors, not weights trained entirely by
MeshAxiom. Architecture and processor configurations are shipped separately;
strict EMA loading supplies the complete backbone without a second weight download.
The DINOv3 license is retained in the model payload. Public redistribution must
respect its terms.

Independent texturing uses external Pixal3D/TRELLIS.2/DINOv3/NAF components and
does not represent newly trained MeshAxiom material weights. Texture enhancement
uses separately acquired RealESRGAN weights. See [materials](docs/MATERIALS.md).

## Validation and release status

**2026-11-30 23:02 JST (14:02 UTC)** — We released the updated MeshAxiom-Base checkpoints for image-to-mesh generation. Vertex diffusion now uses the 250K-step EMA (180K + 70K), topology diffusion uses the 11K-step EMA (10K + 1K), and the topology autoencoder uses the 30K-step EMA. [Model download](https://huggingface.co/AlayaLab/MeshAxiom-Base)

On 384 validation objects at 4K and 8K requested faces, mean rigid-aligned Chamfer distance fell by 2.18% and mean face-count error fell from 8.73% to 7.95% relative to the 180K/10K/30K reference. The 95% interval for the raw Chamfer change includes zero. This comparison used the 180K reference and provides no direct comparison to the previous public 100K model. [Validation record](VALIDATION.json)

Use the [previous public model revision](https://huggingface.co/AlayaLab/MeshAxiom-Base/tree/ef262dbfab57e19b80b377a5b48f2005c3d6c2bb) for the 100K/10K/30K checkpoints. See [release terms](LICENSE.md) for the weights and bundled third-party components.
