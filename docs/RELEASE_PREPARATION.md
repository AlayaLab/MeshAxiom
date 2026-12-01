# Release status

MeshAxiom Exact inference code is available on GitHub and the Base model weights
are public on [Hugging Face](https://huggingface.co/AlayaLab/MeshAxiom-Base).
The optional Docker Space remains a deployment template. All public generation interfaces
use Exact. Internal naming and the topology metadata label have been migrated to
MeshAxiom. The private preparation record retains the original source mappings.

The current release uses vertex EMA 250K, topology EMA 11K and VAE EMA 30K.
Training checkpoints, optimizer state and training data are excluded from the
source repository. The separate model payload contains only the accepted EMA
checkpoints and required metadata. Material and
texture enhancement interfaces remain independent.

The [versioned model](https://huggingface.co/AlayaLab/MeshAxiom-Base/tree/base-250k-11k-30k) includes the weight manifest, file checksums and validation record. The [previous public release](https://huggingface.co/AlayaLab/MeshAxiom-Base/tree/ef262dbfab57e19b80b377a5b48f2005c3d6c2bb) remains available at its fixed revision. See the [source license and scope](../LICENSE.md) and the [weight terms](https://huggingface.co/AlayaLab/MeshAxiom-Base/blob/main/LICENSE.md) for the embedded DINOv3 components.

GitHub source/wheel archives must contain no model checkpoints, runtime outputs,
private infrastructure paths, credentials, obsolete package names or development
datasets. Model payload archives must contain the verified inference files and
checksum manifest. The release audit checks the actual built artifacts as well
as the source tree. No automatic public upload is part of these scripts.
