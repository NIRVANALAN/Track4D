# Model zoo

All adapters are hosted at [yslan/Track4D-2026](https://huggingface.co/yslan/Track4D-2026). They are LoRA/auxiliary checkpoints and require the stated Wan2.1 base model.

| Name | Base model | Native contract | SHA256 |
|---|---|---|---|
| NCMV step 4000 | Wan2.1-T2V-14B | 512 x 512 x 49, rank 64, width concat | `602325eeb842d053f9479b2a54d9b79341c78bfe388fd2228b9ebf4a816976a8` |
| Joint RTV+NCMV step 5000 | Wan2.1-I2V-14B-480P | diverse-reso 49f, rank 64, K3 residual + NCMV | `6359b910008231a6ea2c035b2ae9e1b583120f7ed45c1bd5ac906c366c7e163a` |
| RTV-only/noQI step 9000 | Wan2.1-I2V-14B-480P | diverse-reso 49f, rank 64, K3 residual | `334cc7dc899247eb6acf7f232a442f9ae9adae9d3c0486700a8c6aa662afe112` |

Run `python scripts/download_checkpoints.py --output-dir checkpoints` to download and verify all three files.
