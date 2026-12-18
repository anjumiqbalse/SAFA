# Spectral-Adaptive Feature Attack (SAFA)

Code for the paper “Enhancing Transferability of Adversarial Attacks via Spectral Masking and Adaptive Cross-Layer Feature-Importance Fusion”.


# Requirements

- Python 3.7
- TensorFlow 1.15.5
- NumPy
- SciPy
- Pillow

# Experiments

#### Introduction

- `Spectral_Adaptive_Feature_Attack.py` generates adversarial examples using SAFA.
- `dls_audit.py` computes calibration statistics and analyzes dynamic layer selection.
- `verify.py` evaluates the generated adversarial examples on different models.

Download the pretrained checkpoints from [TF-Slim](https://github.com/tensorflow/models/tree/master/research/slim) and [Adversarial ImageNet Models](https://github.com/tensorflow/models/tree/archive/research/adv_imagenet_models). Place them in `./models_tf/` using the paths defined in `utils.py`.

Place the clean images in `./dataset/images/`. Their numerical filename order must match `labels.txt`.

#### Example Usage

##### Generate adversarial examples with SAFA

```bash
python Spectral_Adaptive_Feature_Attack.py --model_name resnet_v1_152 --GPU_ID 0 --dls_mode image_zcv --output_dir ./adv/SAFA/

```

##### Evaluate the attack success rate

```bash
python verify.py --ori_path ./dataset/images/ --adv_path ./adv/SAFA/ --output_file ./log.csv
```
