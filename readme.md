# Brownian Bridge Diffusion Models
***
#### [BBDM: Image-to-image Translation with Brownian Bridge Diffusion Models](https://arxiv.org/abs/2205.07680)
https://arxiv.org/abs/2205.07680

**Bo Li, Kai-Tao Xue, Bin Liu, Yu-Kun Lai**

![img](resources/BBDM_architecture.png)

## 설치
```commandline
conda env create -f environment.yml
conda activate BBDM
```

`torch`/`torchvision`/`torchaudio`는 고정x, 별도 설치
```commandline
pip install torch==2.8.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```
(`nvidia-smi`로 확인한 본인 CUDA 버전에 맞는 것을 선택. 위 조합은 RTX 2080 Ti / driver 595.71 / CUDA 12.8 환경에서 동작을 확인한 조합.)

## 데이터 준비
### Paired translation task (짝지어진 이미지 변환)
her2match 데이터 경로
```yaml
your_dataset_path/train/A  # 학습 reference
your_dataset_path/train/B  # 학습 ground truth
your_dataset_path/val/A  # validation reference
your_dataset_path/val/B  # validation ground truth
your_dataset_path/test/A  # test reference
your_dataset_path/test/B  # test ground truth
```
이후 config 파일에 데이터셋 설정 지정:
```yaml
dataset_name: 'your_dataset_name'
dataset_type: 'custom_aligned'
dataset_config:
  dataset_path: 'your_dataset_path'
```

### Colorization과 Inpainting
reference 이미지를 ground truth로부터 생성. 경로는 아래처럼 구성:
```yaml
your_dataset_path/train  # 학습 ground truth
your_dataset_path/val  # validation ground truth
your_dataset_path/test  # test ground truth
```

#### Colorization
일반화를 위해 흑백 이미지와 ground truth 모두 RGB 형식으로 처리. 제공된 dataset type을 쓰거나 직접 구현 가능.
```yaml
dataset_name: 'your_dataset_name'
dataset_type: 'custom_colorization or implement_your_dataset_type'
dataset_config:
  dataset_path: 'your_dataset_path'
```

#### Inpainting
ground truth의 25%~50%를 무작위로 마스킹. 제공된 dataset type을 쓰거나 직접 구현 가능.
```yaml
dataset_name: 'your_dataset_name'
dataset_type: 'custom_inpainting or implement_your_dataset_type'
dataset_config:
  dataset_path: 'your_dataset_path'
```

## 학습(Train)과 테스트(Test)
### Config 파일 지정
<font color=violet><b>configs/Template-*.yaml</b></font> 템플릿을 기반으로 config 파일을 수정.
Pixel space BBDM 템플릿은 <font color=violet><b>Template-BBDM.yaml</b></font>이며 **configs/** 폴더에 있고, latent depth 4/8/16에 대한 latent space BBDM 템플릿은 각각 <font color=violet><b>Template-LBBDM-f4.yaml, Template-LBBDM-f8.yaml, Template-LBBDM-f16.yaml</b></font>.

VQGAN 체크포인트 경로와 데이터셋 경로 지정.
### 학습/테스트 shell 스크립트 지정
<font color=violet><b>configs/Template-shell.sh</b></font> 템플릿을 기반으로 shell 파일을 작성.

처음부터 학습하려면:
```commandline
python3 main.py --config configs/Template_LBBDM_f4.yaml --train --sample_at_start --save_top --gpu_ids 0 
```

이어서 학습하려면 학습 파트에 모델/optimizer 체크포인트 경로 지정.
```commandline
python3 main.py --config configs/Template_LBBDM_f4.yaml --train --sample_at_start --save_top --gpu_ids 0 
--resume_model path/to/model_ckpt --resume_optim path/to/optim_ckpt
```

전체 test 데이터셋을 샘플링해서 지표를 평가하려면:
```commandline
python3 main.py --config configs/Template_LBBDM_f4.yaml --sample_to_eval --gpu_ids 0 --resume_model path/to/model_ckpt
```

테스트 시에는 optimizer 체크포인트 필요, 커맨드라인에서 지정한 체크포인트 경로가 config 파일의 설정보다 우선.

분산 학습(distributed training)을 하려면 **--gpu_ids**를 원하는 GPU 목록으로 지정.
```commandline
python3 main.py --config configs/Template_LBBDM_f4.yaml --sample_to_eval --gpu_ids 0,1,2,3 --resume_model path/to/model_ckpt
```

### 실행
```commandline
sh shell/your_shell.sh
```

## Pretrained Models
모든 모델을 LDM의 동일한 VQGAN 모델 기반으로 재학습.

LDM에서 제공하는 사전학습 VQGAN 모델은 모든 task에 바로 사용 가능.
https://github.com/CompVis/latent-diffusion#bibtex

저희가 사용한 VQGAN 체크포인트(VQ-4,8,16)는 아래와 같으며, 모두 위 LDM 페이지에서 찾을 수 있음:

VQGAN-4: https://ommer-lab.com/files/latent-diffusion/vq-f4.zip  
VQGAN-8: https://ommer-lab.com/files/latent-diffusion/vq-f8.zip  
VQGAN-16: https://heibox.uni-heidelberg.de/f/0e42b04e2e904890a9b6/?dl=1

`configs/her2match_config.yaml`(LBBDM-f4)은 VQGAN-4 체크포인트가 `pretrained/vqgan/model.ckpt`에 있어야 함. `bash setup.sh`로 자동 다운로드 가능.

모델은 모두 여기서 찾을 수 있음.
https://pan.baidu.com/s/1xmuAHrBt9rhj7vMu5HIhvA?pwd=hubb

## Acknowledgement
이 코드는 Latent Diffusion Model과 VQGAN을 기반으로 구현.

[Latent Diffusion Models](https://github.com/CompVis/latent-diffusion#bibtex)  
[VQGAN](https://github.com/CompVis/taming-transformers)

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
