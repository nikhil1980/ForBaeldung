import torch, os
import matplotlib.pyplot as plt
from torchvision import transforms
from diffusers import DDPMPipeline

# -------------- CONFIG --------------
device   = "cuda" if torch.cuda.is_available() else "cpu"
model_id = "google/ddpm-celebahq-256"
pipe     = DDPMPipeline.from_pretrained(model_id).to(device)

# exactly 50 diffusion steps
pipe.scheduler.set_timesteps(100)
ts       = pipe.scheduler.timesteps                   # length=50
betas    = pipe.scheduler.betas.to(device)            # [50]
alphas   = 1.0 - betas                                # [50]
alpha_bar = torch.cumprod(alphas, dim=0)              # [50]

# -------------- 1) SAMPLE x₀ --------------
with torch.no_grad():
    img0 = pipe(num_inference_steps=100).images[0]

tfm = transforms.Compose([
    transforms.Resize((256,256)),
    transforms.ToTensor(),
    transforms.Normalize([0.5],[0.5]),
])
x0 = tfm(img0).unsqueeze(0).to(device)                 # shape (1,3,256,256)

# prepare dirs
os.makedirs("forward_steps", exist_ok=True)
os.makedirs("reverse_steps", exist_ok=True)

# -------------- 2) FORWARD diffusion --------------
x = x0.clone()
# save x₀
out = (x[0].cpu()*0.5 + 0.5).clamp(0,1)
plt.imsave("forward_steps/step_000.png", out.permute(1,2,0).numpy())

for i, t in enumerate(ts, start=1):
    eps = torch.randn_like(x)
    # closed‐form noising: x_t = sqrt(ᾱᵢ)*x₀ + sqrt(1−ᾱᵢ)*ε
    x = torch.sqrt(alpha_bar[i-1]) * x0 + torch.sqrt(1 - alpha_bar[i-1]) * eps
    if i % 5 == 0:
        out = (x[0].cpu()*0.5 + 0.5).clamp(0,1)
        plt.imsave(f"forward_steps/step_{i:03}.png", out.permute(1,2,0).numpy())

# -------------- 3) REVERSE analytic inversion --------------
# start from the final noisy x (which *is* x₅₀)
x_rev = x.clone()
# save step_000 = pure noise
out = (x_rev[0].cpu()*0.5 + 0.5).clamp(0,1)
plt.imsave("reverse_steps/step_000.png", out.permute(1,2,0).numpy())

# invert each forward step exactly
for i in range(1, 101):
    # invert x_{50−(i−1)} → x_{50−i}
    alpha_bar_prev = alpha_bar[50 - i - 1] if i < 50 else alpha_bar[0]
    eps_prev = (x_rev - torch.sqrt(alpha_bar_prev) * x0) / torch.sqrt(1 - alpha_bar_prev)
    # now recover x₀ piece by piece (this is algebraic inverse of the above)
    x_rev = (x_rev - torch.sqrt(1 - alpha_bar_prev) * eps_prev) / torch.sqrt(alpha_bar_prev)

    # save every 5 steps
    if i % 5 == 0:
        # step_i corresponds to x_{50−i}
        out = (x_rev[0].cpu()*0.5 + 0.5).clamp(0,1)
        plt.imsave(f"reverse_steps/step_{i:03}.png", out.permute(1,2,0).numpy())

print("Done! ▶️")
print("- forward_steps/step_000 = original")
print("- forward_steps/step_0100 = noise")
print("- reverse_steps/step_000 = noise")
print("- reverse_steps/step_0100 = recovered original")
