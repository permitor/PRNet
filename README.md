# PRNet: Prior-Guided Rectification Network for RGB-D Salient Object Detection

Yunping Zheng, Ke Xu, Mudar Sarem

**[Paper](https://ieeexplore.ieee.org/document/11770373/) (IEEE TCSVT 2026)**

## Requirements

| Software | Version |
|:---:|:---:|
| Python | 3.8 |
| PyTorch | 2.1.2 (CUDA 12.1) |
| NumPy | 1.24.4 |
| Pillow | 10.4.0 |
| packaging | 25.0 |

## Experiments

Run the commands below from the directory containing `train.py` and `test.py`.

### Data preparation

Use `datasets/train/` and `datasets/test/<dataset>/`. Match filename stems across `RGB/`, `depth/` and `depth_pseudo/`. Include `GT/` for training and validation.

Generate grayscale PNGs with [Depth Anything V1-Large](https://github.com/LiheYoung/Depth-Anything) ([weights](https://huggingface.co/spaces/LiheYoung/Depth-Anything/blob/main/checkpoints/depth_anything_vitl14.pth)) and save them in `depth_pseudo/`.

### Training

Place [transnext_micro_224_1k.pth](https://huggingface.co/DaiShiResearch/transnext-micro-224-1k/resolve/main/transnext_micro_224_1k.pth) next to `train.py`.

```bash
python train.py
```

The best checkpoint is saved to `checkpoints/PRNet_best.pth`.

### Testing

Place `PRNet_best.pth` from the [Model Zoo](#model-zoo) next to `test.py`. If that file is absent, the script loads `checkpoints/PRNet_best.pth`.

```bash
python test.py
```

The script saves prediction maps as PNG files in `results/<dataset>/`.

We generated the released maps on an RTX 3090 with BF16 and the [TransNeXt swattention extension](https://github.com/DaiShiResearch/TransNeXt#cuda-implementation).

## Results

### Model Zoo

| Name | Backbone | Params | FLOPs | Weight |
|:---:|:---:|:---:|:---:|:---:|
| PRNet | TransNeXt-Micro | 33.0M | 23.2G | [PRNet_best](https://pan.baidu.com/s/1H8Bs4uv0Yp3_3pXxZQpSPw?pwd=ra7p) |

### Prediction maps

Download the [PRNet prediction maps](https://pan.baidu.com/s/1LFO-VAHet334aOp67kfhKQ?pwd=zasp) for all seven RGB-D datasets.

## Citation

```bibtex
@article{zheng2026prnet,
  author  = {Zheng, Yunping and Xu, Ke and Sarem, Mudar},
  title   = {{PRNet}: Prior-Guided Rectification Network for {RGB-D} Salient Object Detection},
  journal = {IEEE Transactions on Circuits and Systems for Video Technology},
  year    = {2026},
  doi     = {10.1109/TCSVT.2026.3749710}
}
```

For questions, contact [zhengyp@scut.edu.cn](mailto:zhengyp@scut.edu.cn).
