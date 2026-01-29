<h2 align="center">
✨Foreground-aware Continuous Semantic Alignment for Open-Vocabulary Object Detection
</h2>

This repository is the official implementation of [**Foreground-aware Continuous Semantic Alignment for Open-Vocabulary Object Detection**]() accepted by [** 2026**]().      
> Qiuyu Liang, Yongqiang Zhang*  

## 📍Installation
### Requirements
- Linux with Cuda == 11.3.
- Python == 3.8.20.
- PyTorch == 1.12.1.
  Install them together at [pytorch.org](https://pytorch.org) to make sure of this.
- MMDetection 3.x: follow [MMDetection 3.x](https://github.com/open-mmlab/mmdetection/tree/3.x).

### Example conda environment setup
```bash
conda create --name cfdet python=3.8.20 -y
conda activate cfdet
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 torchaudio==0.12.1 --extra-index-url https://download.pytorch.org/whl/cu113

# under your working directory

git clone https://github.com/llqy123/CFDet.git
cd CFDet
pip install openmim mmengine
mim install "mmcv>=2.0.0rc4"
mim install mmdet>=3.0.0rc6
pip install -r requirements.txt
```

## 🚀Benchmark evaluation and training

Please first [prepare datasets](prepare_datasets.md).

Similar to baseline [**VLDet**](https://github.com/clin1223/VLDet), our CADet models are finetuned on the corresponding [Box-Supervised models](https://drive.google.com/drive/folders/1ngb1mBOUvFpkcUM7D3bgIkMdUj2W5FUa?usp=sharing) (indicated by MODEL.WEIGHTS in the config files). Please train or download the Box-Supervised model and place them under CADet_ROOT/models/ before training the CADet models.

To train a model with OV-COCO dataset with 8 GPUs, run

```
python -m torch.distributed.launch --nnodes 1 --node_rank 0 --master_addr "127.0.0.1" --nproc_per_node 8 --master_port 29500 tools/train.py configs/coco_caption_faster_rcnn_r50_caffe_c4_90k.py --launcher pytorch
``` 

To evaluate a model with a trained model with 8 GPUs, run 

```
python -m torch.distributed.launch --nnodes 1 --node_rank 0 --master_addr "127.0.0.1" --nproc_per_node 8 --master_port 29500 tools/test.py configs/coco_caption_faster_rcnn_r50_caffe_c4_90k.py /path/to/weight.pth --launcher pytorch
``` 

Download the trained network weights.

| OV-COCO  | Novel AP50 | Base AP50 | Overall AP50 | Weight |
|----------|-----------|-----------------|-----------------|-----------------|
| [config_OV-COCO_RN50](configs/coco_caption_faster_rcnn_r50_caffe_c4_90k.py) | 37.9      | 55.4            |50.8             | paper| 
| [config_OV-COCO_RN50](configs/coco_caption_faster_rcnn_r50_caffe_c4_90k.py) | 37.9      | 55.2            |50.7            | [weight](https://drive.google.com/file/d/18zIBO3Ca2gdmytFaNFrVj6xdl6PuazCh/view?usp=drive_link)| 
<p align="left">
<img src="COCO_result.png" width=80%>
<p>

## 🙏Citation

If you find this project useful for your research, please use the following BibTeX entry.

```

```

## 🤝Acknowledgement
This repository was built on top of [MMDetection 3.x](https://github.com/open-mmlab/mmdetection/tree/3.x), [BARON](https://github.com/wusize/ovdet) and [Segment Anything Model](https://github.com/facebookresearch/segment-anything/tree/main). We thank for their hard work.
