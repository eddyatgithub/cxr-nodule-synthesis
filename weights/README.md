# Weights

| File | Source | SHA-256 |
| :--- | :--- | :--- |
| `unet-6v.pt` | Lung segmentation network of [IlliaOvcharenko/lung-segmentation](https://github.com/IlliaOvcharenko/lung-segmentation) (`models/unet-6v.pt`, MIT licence), used as published | `300bed9f54b07b07be38331f3764adb7f0c2b33cc1995fc80cf086f782377bda` |
| `generator.pth` | Trained with `pix2pixhd/train.sh` (730 MB, not stored in this repository) | `542e39b1593a0056fe1c67f47366128876ba837916289c76001e0a7fc044585e` |

Download the segmentation network with `scripts/00_get_lung_unet.sh`. The second checksum identifies the generator used in the paper.
The generator weights are available from the corresponding author for non-commercial research on request; they are not
redistributed here because the generator was trained on NODE21 (CC BY-NC-ND 4.0).
A newly trained generator will have a different checksum and will not reproduce the synthetic images exactly.
