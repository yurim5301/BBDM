# Brownian Bridge Diffusion Models
***
#### [BBDM: Image-to-image Translation with Brownian Bridge Diffusion Models](https://arxiv.org/abs/2205.07680)
https://arxiv.org/abs/2205.07680

**Bo Li, Kai-Tao Xue, Bin Liu, Yu-Kun Lai**

![img](resources/BBDM_architecture.png)

## 정리
```commandline
git clone git@github.com:yurim5301/BBDM.git
cd BBDM
conda env create -f environment.yml
conda activate BBDM
pip install torch==2.8.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 (맞는 걸로 설치)
bash setup.sh
python3 main.py --config configs/her2match_config.yaml --train --sample_at_start --save_top --gpu_ids 0'

her2match 경로가 바뀌었다면 바뀐 경로로 재설정
```


## Citation
```
@inproceedings{li2023bbdm,
  title={BBDM: Image-to-image translation with Brownian bridge diffusion models},
  author={Li, Bo and Xue, Kaitao and Liu, Bin and Lai, Yu-Kun},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={1952--1961},
  year={2023}
}
```
