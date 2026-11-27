# Local Image Generation (RTX 4060 8 GB VRAM)

A lightweight, zero-cost local image generation system powered by **ComfyUI** (`--lowvram`), **Nunchaku INT4**, and **GGUF**—designed for **2D cel-shaded clicker/tycoon backgrounds**, **low-poly 3D game props**, and **silhouette-locked reference restyling**.

---

## Architecture

```mermaid
flowchart TD
    Input["Prompt or Reference Input"] --> Router{"LocalComfyImageClient"}

    Router -->|"Fast Low-Poly Props (T2I)"| ZImage["generate_z_image(): Z-Image-Turbo 6B Q4_K_M + Qwen3-4B Q4_K_M"]
    Router -->|"16:9 Backgrounds & High-Cohesion Props"| FluxDev["generate_flux1_dev(): FLUX.1-dev Nunchaku INT4 + optional LoRA"]
    Router -->|"Strict Silhouette Lock"| ControlNet["generate_flux1_controlnet(): FLUX.1-dev INT4 + Canny ControlNet"]
    Router -->|"Photo-to-Style / Isometric 3D"| Kontext["generate_kontext_edit(): FLUX.1-Kontext-dev INT4 + LoRA"]

    ZImage --> Comfy["Local ComfyUI Server (127.0.0.1:8188)"]
    FluxDev --> Comfy
    ControlNet --> Comfy
    Kontext --> Comfy
    Comfy --> Free["free_vram(): POST /free (Releases 8 GB VRAM)"]
```

---

## Installed Models (`C:\ComfyUI\models\`)

| Type | File | Purpose |
| :--- | :--- | :--- |
| **Diffusion** | `z_image_turbo-Q4_K_M.gguf` | Fast 9-step VLM-backed T2I (`Qwen3-4B`) |
| **Diffusion** | `svdq-int4_r32-flux.1-dev.safetensors` | 20-step high-cohesion T2I & ControlNet (`Nunchaku INT4`) |
| **Diffusion** | `svdq-int4_r32-flux.1-kontext-dev.safetensors` | Image-to-image style transfer & isometric 3D |
| **Text Encoders** | `Qwen3-4B-Q4_K_M.gguf`, `clip_l.safetensors`, `t5xxl_fp8_e4m3fn.safetensors` | Quantized encoders for 8 GB VRAM |
| **VAE** | `ae.safetensors` | Flux1 / Lumina2 VAE |
| **ControlNet** | `flux1-canny-instantx.safetensors` | Pixel-accurate edge locking |
| **LoRAs** | `game_asst.safetensors`, `low_poly_kontext_dev.safetensors`, `fal_3d_game_assets_kontext.safetensors` | Game-asset & low-poly style adapters |

---

## Quick Start

1. **Start ComfyUI** (`--lowvram` for 8 GB GPUs):
   ```powershell
   C:\ComfyUI\venv\Scripts\python.exe C:\ComfyUI\main.py --lowvram --listen 127.0.0.1 --port 8188
   ```

2. **Generate an Empty 16:9 Clicker Background (`FLUX.1-dev INT4`):**
   ```python
   from local_image_client import LocalComfyImageClient

   client = LocalComfyImageClient()
   client.generate_flux1_dev(
       prompt=(
           "2D hand-drawn comic book illustration, clean black ink outlines, cel-shaded stylized video game environment background. "
           "Wide empty space underneath a concrete highway bridge at dusk, calm river and city skyline, completely empty flat concrete ground."
       ),
       output_path="under_bridge_empty.png",
       width=1280,
       height=720,
       steps=20,
       lora_name=None,
   )
   client.free_vram()
   ```

3. **Generate a Stylized Low-Poly Prop (`Z-Image-Turbo`):**
   ```python
   client.generate_z_image(
       prompt="Stylized low-poly 3D game prop of a wooden fishing rod, pure white background (#FFFFFF), shadowless lighting.",
       output_path="fishing_rod.png",
       width=768,
       height=768,
       steps=9,
   )
   client.free_vram()
   ```
