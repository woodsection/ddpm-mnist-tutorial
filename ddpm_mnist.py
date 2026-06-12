"""DDPM (Denoising Diffusion Probabilistic Models) for MNIST — from scratch.

Ho et al. 2020 (https://arxiv.org/abs/2006.11239) 구현.
외부 diffusion 라이브러리 없이 PyTorch만 사용.

구성:
  1. DDPMScheduler  — linear beta 스케줄, forward process q(x_t|x_0), reverse step p(x_{t-1}|x_t)
  2. UNet           — sinusoidal time embedding + ResBlock + self-attention
  3. train          — epsilon-prediction MSE loss, EMA
  4. sample         — ancestral sampling (T스텝 전부 역방향)

사용법:
  uv run python ddpm_mnist.py train --epochs 30
  uv run python ddpm_mnist.py sample --checkpoint outputs/ddpm_mnist.pt --num 64
"""

import argparse
import copy
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image


# ---------------------------------------------------------------------------
# 1. Noise scheduler
# ---------------------------------------------------------------------------

class DDPMScheduler(nn.Module):
    """Linear beta 스케줄 기반 DDPM forward/reverse process.

    notation (논문 그대로):
      beta_t        : 각 스텝의 노이즈 분산
      alpha_t       = 1 - beta_t
      alpha_bar_t   = prod_{s<=t} alpha_s
    """

    def __init__(self, timesteps: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02):
        super().__init__()
        self.timesteps = timesteps

        betas = torch.linspace(beta_start, beta_end, timesteps)
        alphas = 1.0 - betas
        alphas_bar = torch.cumprod(alphas, dim=0)
        alphas_bar_prev = F.pad(alphas_bar[:-1], (1, 0), value=1.0)

        # buffer로 등록해서 .to(device) 한 번으로 전부 이동
        self.register_buffer("betas", betas)
        self.register_buffer("sqrt_alphas_bar", torch.sqrt(alphas_bar))
        self.register_buffer("sqrt_one_minus_alphas_bar", torch.sqrt(1.0 - alphas_bar))
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))
        # q(x_{t-1} | x_t, x_0) 의 분산 (posterior variance)
        self.register_buffer(
            "posterior_variance", betas * (1.0 - alphas_bar_prev) / (1.0 - alphas_bar)
        )

    @staticmethod
    def _gather(buf: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """(B,) 인덱스 t로 계수를 뽑아 (B,1,1,1)로 broadcast 가능하게 reshape."""
        return buf[t].view(-1, 1, 1, 1)

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Forward process: x_t = sqrt(abar_t) * x_0 + sqrt(1-abar_t) * eps  (식 4)."""
        return (
            self._gather(self.sqrt_alphas_bar, t) * x0
            + self._gather(self.sqrt_one_minus_alphas_bar, t) * noise
        )

    @torch.no_grad()
    def step(self, eps_pred: torch.Tensor, t: int, x_t: torch.Tensor) -> torch.Tensor:
        """Reverse process 한 스텝: x_t -> x_{t-1}  (Algorithm 2).

        mu_theta = 1/sqrt(alpha_t) * (x_t - beta_t/sqrt(1-abar_t) * eps_theta)
        """
        bt = torch.tensor([t], device=x_t.device)
        mean = self._gather(self.sqrt_recip_alphas, bt) * (
            x_t
            - self.betas[t] / self.sqrt_one_minus_alphas_bar[t] * eps_pred
        )
        if t == 0:
            return mean
        noise = torch.randn_like(x_t)
        return mean + torch.sqrt(self.posterior_variance[t]) * noise


# ---------------------------------------------------------------------------
# 2. UNet
# ---------------------------------------------------------------------------

class SinusoidalTimeEmbedding(nn.Module):
    """Transformer 스타일 sinusoidal embedding: t (B,) -> (B, dim)."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / (half - 1)
        )
        args = t.float()[:, None] * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResidualBlock(nn.Module):
    """GroupNorm + SiLU + Conv 두 번, 사이에 time embedding을 더하는 residual block."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(F.silu(temb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    """Single-head self-attention (공간 위치들 간 attention)."""

    def __init__(self, ch: int):
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=1)
        q = q.reshape(b, c, h * w).permute(0, 2, 1)  # (B, HW, C)
        k = k.reshape(b, c, h * w)                   # (B, C, HW)
        v = v.reshape(b, c, h * w).permute(0, 2, 1)  # (B, HW, C)
        attn = torch.softmax(q @ k / math.sqrt(c), dim=-1)  # (B, HW, HW)
        out = (attn @ v).permute(0, 2, 1).reshape(b, c, h, w)
        return x + self.proj(out)


class Block(nn.Module):
    """ResidualBlock + (해당 해상도에서) self-attention."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int, attn: bool, dropout: float = 0.1):
        super().__init__()
        self.res = ResidualBlock(in_ch, out_ch, time_dim, dropout)
        self.attn = AttentionBlock(out_ch) if attn else nn.Identity()

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        return self.attn(self.res(x, temb))


class Downsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet(nn.Module):
    """DDPM 논문 구조의 축소판 UNet. eps_theta(x_t, t)를 예측한다.

    해상도 흐름 (img_size=32, mults=(1,2,2) 기준):
      32x32(base) -> 16x16(2x, attn) -> 8x8(2x) -> mid(attn) -> 다시 위로
    """

    NUM_RES_BLOCKS = 2

    def __init__(
        self,
        in_ch: int = 1,
        base: int = 64,
        mults: tuple = (1, 2, 2),
        attn_resolutions: tuple = (16,),
        img_size: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        time_dim = base * 4
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(base),
            nn.Linear(base, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        self.stem = nn.Conv2d(in_ch, base, 3, padding=1)

        # --- down path ---
        self.downs = nn.ModuleList()
        skip_chs = [base]  # skip connection 채널 수 기록 (stem 출력 포함)
        ch = base
        res = img_size
        for i, m in enumerate(mults):
            out = base * m
            for _ in range(self.NUM_RES_BLOCKS):
                self.downs.append(Block(ch, out, time_dim, attn=res in attn_resolutions, dropout=dropout))
                ch = out
                skip_chs.append(ch)
            if i < len(mults) - 1:
                self.downs.append(Downsample(ch))
                skip_chs.append(ch)
                res //= 2

        # --- middle ---
        self.mid1 = Block(ch, ch, time_dim, attn=True, dropout=dropout)
        self.mid2 = Block(ch, ch, time_dim, attn=False, dropout=dropout)

        # --- up path (레벨마다 NUM_RES_BLOCKS+1개: downsample 직전 skip까지 소비) ---
        self.ups = nn.ModuleList()
        for i, m in reversed(list(enumerate(mults))):
            out = base * m
            for _ in range(self.NUM_RES_BLOCKS + 1):
                self.ups.append(
                    Block(ch + skip_chs.pop(), out, time_dim, attn=res in attn_resolutions, dropout=dropout)
                )
                ch = out
            if i > 0:
                self.ups.append(Upsample(ch))
                res *= 2
        assert not skip_chs

        self.out_norm = nn.GroupNorm(8, ch)
        self.out_conv = nn.Conv2d(ch, in_ch, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        temb = self.time_mlp(t)

        h = self.stem(x)
        skips = [h]
        for m in self.downs:
            h = m(h) if isinstance(m, Downsample) else m(h, temb)
            skips.append(h)

        h = self.mid1(h, temb)
        h = self.mid2(h, temb)

        for m in self.ups:
            if isinstance(m, Upsample):
                h = m(h)
            else:
                h = m(torch.cat([h, skips.pop()], dim=1), temb)

        return self.out_conv(F.silu(self.out_norm(h)))


# ---------------------------------------------------------------------------
# 3. EMA (exponential moving average) — 샘플 품질을 크게 올려준다
# ---------------------------------------------------------------------------

class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v, alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def state_dict(self):
        return self.shadow


# ---------------------------------------------------------------------------
# 4. Sampling (Algorithm 2)
# ---------------------------------------------------------------------------

@torch.no_grad()
def sample(model: nn.Module, scheduler: DDPMScheduler, num: int, img_size: int, device: torch.device,
           log_every: int = 0) -> torch.Tensor:
    """x_T ~ N(0, I) 에서 시작해 T 스텝 전부 역방향으로 denoise."""
    model.eval()
    x = torch.randn(num, 1, img_size, img_size, device=device)
    for t in reversed(range(scheduler.timesteps)):
        t_batch = torch.full((num,), t, device=device, dtype=torch.long)
        eps_pred = model(x, t_batch)
        x = scheduler.step(eps_pred, t, x)
        if log_every and t % log_every == 0:
            print(f"  sampling t={t}")
    return x.clamp(-1, 1)


# ---------------------------------------------------------------------------
# 5. Training (Algorithm 1)
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_dataloader(batch_size: int, img_size: int) -> DataLoader:
    # MNIST 28x28 -> 32x32로 pad (다운샘플 2회가 깔끔하게 떨어지도록), [-1, 1] 정규화
    tf = transforms.Compose([
        transforms.Pad((img_size - 28) // 2),
        transforms.ToTensor(),
        transforms.Normalize(0.5, 0.5),
    ])
    ds = datasets.MNIST("data", train=True, download=True, transform=tf)
    return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=2,
                      drop_last=True, persistent_workers=True)


def save_sample_grid(model_cfg: dict, ema_state: dict, scheduler: DDPMScheduler, device: torch.device,
                     path: str, num: int = 64):
    """EMA 가중치로 별도 모델을 만들어 샘플 grid 저장."""
    ema_model = UNet(**model_cfg).to(device)
    ema_model.load_state_dict(ema_state)
    imgs = sample(ema_model, scheduler, num, model_cfg["img_size"], device)
    save_image(imgs * 0.5 + 0.5, path, nrow=int(math.sqrt(num)))
    del ema_model


def train(args):
    device = get_device()
    print(f"device: {device}")
    os.makedirs("outputs/samples", exist_ok=True)

    model_cfg = dict(in_ch=1, base=args.base, mults=(1, 2, 2), attn_resolutions=(16,),
                     img_size=args.img_size, dropout=0.1)
    model = UNet(**model_cfg).to(device)
    print(f"params: {sum(p.numel() for p in model.parameters()):,}")

    scheduler = DDPMScheduler(timesteps=args.timesteps).to(device)
    ema = EMA(model, decay=args.ema_decay)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loader = get_dataloader(args.batch_size, args.img_size)

    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x0, _ in loader:
            x0 = x0.to(device)
            # Algorithm 1: t ~ U(0, T), eps ~ N(0,I), loss = ||eps - eps_theta(x_t, t)||^2
            t = torch.randint(0, scheduler.timesteps, (x0.shape[0],), device=device)
            noise = torch.randn_like(x0)
            x_t = scheduler.add_noise(x0, noise, t)
            loss = F.mse_loss(model(x_t, t), noise)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model)

            step += 1
            if step % args.log_every == 0:
                print(f"epoch {epoch} step {step} loss {loss.item():.4f}")
            if args.max_steps and step >= args.max_steps:
                break
        else:
            # epoch 끝: 체크포인트 + 샘플 grid 저장
            ckpt = {
                "model": model.state_dict(),
                "ema": ema.state_dict(),
                "model_cfg": model_cfg,
                "timesteps": args.timesteps,
                "epoch": epoch,
            }
            torch.save(ckpt, "outputs/ddpm_mnist.pt")
            if args.sample_every and epoch % args.sample_every == 0:
                print(f"epoch {epoch}: sampling...")
                save_sample_grid(model_cfg, ema.state_dict(), scheduler, device,
                                 f"outputs/samples/epoch_{epoch:03d}.png")
            continue
        break  # max_steps 도달

    # max_steps로 끊겼어도 체크포인트는 남긴다
    torch.save({
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "model_cfg": model_cfg,
        "timesteps": args.timesteps,
    }, "outputs/ddpm_mnist.pt")
    print("saved outputs/ddpm_mnist.pt")


def sample_cli(args):
    device = get_device()
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model_cfg = ckpt["model_cfg"]
    # tuple이 list로 저장될 수 있으므로 복원
    model_cfg["mults"] = tuple(model_cfg["mults"])
    model_cfg["attn_resolutions"] = tuple(model_cfg["attn_resolutions"])

    model = UNet(**model_cfg).to(device)
    model.load_state_dict(ckpt["ema"] if args.use_ema else ckpt["model"])
    scheduler = DDPMScheduler(timesteps=ckpt["timesteps"]).to(device)

    print(f"sampling {args.num} images ({ckpt['timesteps']} steps) on {device}...")
    imgs = sample(model, scheduler, args.num, model_cfg["img_size"], device, log_every=200)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    save_image(imgs * 0.5 + 0.5, args.out, nrow=int(math.sqrt(args.num)))
    print(f"saved {args.out}")


def main():
    p = argparse.ArgumentParser(description="DDPM on MNIST from scratch")
    sub = p.add_subparsers(dest="cmd", required=True)

    tp = sub.add_parser("train")
    tp.add_argument("--epochs", type=int, default=30)
    tp.add_argument("--batch-size", type=int, default=128)
    tp.add_argument("--lr", type=float, default=2e-4)
    tp.add_argument("--timesteps", type=int, default=1000)
    tp.add_argument("--base", type=int, default=64, help="UNet base channels")
    tp.add_argument("--img-size", type=int, default=32)
    tp.add_argument("--ema-decay", type=float, default=0.999)
    tp.add_argument("--log-every", type=int, default=100)
    tp.add_argument("--sample-every", type=int, default=1, help="N epoch마다 샘플 grid 저장 (0=끔)")
    tp.add_argument("--max-steps", type=int, default=0, help="디버그용 step 제한 (0=무제한)")
    tp.set_defaults(fn=train)

    sp = sub.add_parser("sample")
    sp.add_argument("--checkpoint", default="outputs/ddpm_mnist.pt")
    sp.add_argument("--num", type=int, default=64)
    sp.add_argument("--out", default="outputs/samples/generated.png")
    sp.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)
    sp.set_defaults(fn=sample_cli)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
