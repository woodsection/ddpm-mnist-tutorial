# DDPM on MNIST — from scratch

[DDPM (Ho et al. 2020)](https://arxiv.org/abs/2006.11239)을 외부 diffusion 라이브러리 없이
PyTorch만으로 구현한 학습용 코드. 전체 구현이 `ddpm_mnist.py` 한 파일에 들어 있다.

## 구성

| 구성요소 | 클래스/함수 | 내용 |
|---|---|---|
| 노이즈 스케줄러 | `DDPMScheduler` | linear beta 스케줄 (1e-4 → 0.02, T=1000), forward process `add_noise` (식 4), reverse step `step` (Algorithm 2) |
| 모델 | `UNet` | sinusoidal time embedding, GroupNorm+SiLU ResBlock, 16×16 해상도 self-attention, skip connection |
| 학습 | `train` | Algorithm 1 — ε-prediction MSE loss, Adam, grad clipping, EMA(0.999) |
| 샘플링 | `sample` | Algorithm 2 — x_T ~ N(0,I)에서 T스텝 ancestral sampling |

MNIST 28×28은 32×32로 zero-pad해서 사용한다 (2회 다운샘플이 깔끔하게 떨어지도록).
픽셀은 [-1, 1]로 정규화.

## 사용법 (uv)

```bash
# 학습 (기본 30 epochs, MPS/CUDA 자동 감지)
uv run python ddpm_mnist.py train --epochs 30

# 샘플 생성 (EMA 가중치 사용, outputs/samples/generated.png에 8x8 grid 저장)
uv run python ddpm_mnist.py sample --num 64
```

매 epoch마다 `outputs/ddpm_mnist.pt` 체크포인트와 `outputs/samples/epoch_NNN.png`
샘플 grid가 저장된다 (`--sample-every`로 조절).

주요 옵션: `--timesteps` (T, 기본 1000), `--base` (UNet 채널, 기본 64),
`--batch-size` (128), `--lr` (2e-4), `--max-steps` (디버그용 step 제한).

## 핵심 수식

- Forward: `x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε`,  ε ~ N(0, I)
- Loss: `E[ ‖ε - ε_θ(x_t, t)‖² ]`  (t ~ Uniform{0..T-1})
- Reverse: `x_{t-1} = 1/√α_t · (x_t - β_t/√(1-ᾱ_t) · ε_θ) + σ_t z`,
  σ_t² = posterior variance `β_t(1-ᾱ_{t-1})/(1-ᾱ_t)`
