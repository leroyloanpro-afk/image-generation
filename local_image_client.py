"""Local ComfyUI REST client for RTX 4060 (8 GB VRAM) asset & map image generation.

Upgraded Local Stack:
1. generate_z_image(...)          - Z-Image-Turbo (6B Q4_K_M) + Qwen3-4B (Q4_K_M): fast VLM-backed T2I (~10-15s)
2. generate_flux1_dev(...)        - FLUX.1-dev (Nunchaku INT4, 20-24 steps) + game_asst LoRA: high-cohesion stylized T2I (~25-35s)
3. generate_flux1_controlnet(...) - FLUX.1-dev (Nunchaku INT4) + Canny ControlNet + game_asst LoRA: exact silhouette lock (~35-45s)
4. generate_kontext_edit(...)     - FLUX.1-Kontext-dev (Nunchaku INT4) + low_poly_kontext_dev LoRA: photo-to-style & view edits (~55s)
5. free_vram()                    - Releases all 8 GB VRAM via /free before 3D reconstruction (Hunyuan3D-2GP / trellis-cli)
"""

import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Optional


DEFAULT_COMFY_URL = "http://127.0.0.1:8188"


class LocalComfyImageClient:
    """Thin, zero-dependency HTTP client for the local ComfyUI server."""

    def __init__(self, base_url: str = DEFAULT_COMFY_URL):
        self.base_url = base_url.rstrip("/")
        self.client_id = str(uuid.uuid4())

    def is_alive(self, timeout: float = 2.0) -> bool:
        """Return True if the local ComfyUI server is reachable."""
        try:
            with urllib.request.urlopen(f"{self.base_url}/system_stats", timeout=timeout) as resp:
                return resp.status == 200
        except Exception:
            return False

    def free_vram(self) -> None:
        """Ask ComfyUI to unload models and free VRAM before running 3D reconstruction."""
        payload = json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/free",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                resp.read()
        except Exception:
            pass

    def _upload_image(self, image_path: Path) -> str:
        """Upload a reference PNG/JPG to ComfyUI's /upload/image endpoint."""
        boundary = f"----ComfyBoundary{uuid.uuid4().hex}"
        filename = image_path.name
        file_bytes = image_path.read_bytes()

        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'
            f"Content-Type: image/png\r\n\r\n"
        ).encode("utf-8") + file_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/upload/image",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["name"]

    def _submit_and_wait(self, workflow: dict, output_path: Path, timeout_s: int) -> Path:
        """Submit a ComfyUI workflow graph and download the resulting image from node 13."""
        payload = json.dumps({"prompt": workflow, "client_id": self.client_id}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/prompt",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            prompt_id = json.loads(resp.read().decode("utf-8"))["prompt_id"]

        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"{self.base_url}/history/{prompt_id}", timeout=60) as resp:
                    history = json.loads(resp.read().decode("utf-8"))
            except (TimeoutError, urllib.error.URLError):
                time.sleep(1.0)
                continue

            if prompt_id in history:
                entry = history[prompt_id]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI generation error: {status}")
                outputs = entry.get("outputs", {})
                if "13" in outputs and outputs["13"].get("images"):
                    img_info = outputs["13"]["images"][0]
                    params = urllib.parse.urlencode({
                        "filename": img_info["filename"],
                        "subfolder": img_info.get("subfolder", ""),
                        "type": img_info.get("type", "output"),
                    })
                    with urllib.request.urlopen(f"{self.base_url}/view?{params}", timeout=30) as img_resp:
                        output_path.write_bytes(img_resp.read())
                    return output_path
            time.sleep(1.0)

        raise TimeoutError(f"ComfyUI generation timed out after {timeout_s}s (prompt_id={prompt_id})")

    def generate_z_image(
        self,
        prompt: str,
        output_path: Path | str,
        width: int = 1024,
        height: int = 1024,
        steps: int = 9,
        shift: float = 3.0,
        seed: Optional[int] = None,
        timeout_s: int = 300,
    ) -> Path:
        """Fast VLM-backed T2I using Z-Image-Turbo (6B Q4_K_M) + Qwen3-4B (Q4_K_M)."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if seed is None:
            seed = random.randint(1, 2**31 - 1)

        workflow = {
            "1": {
                "class_type": "UnetLoaderGGUF",
                "inputs": {"unet_name": "z_image_turbo-Q4_K_M.gguf"},
            },
            "2": {
                "class_type": "ModelSamplingAuraFlow",
                "inputs": {"model": ["1", 0], "shift": shift},
            },
            "3": {
                "class_type": "CLIPLoaderGGUF",
                "inputs": {"clip_name": "Qwen3-4B-Q4_K_M.gguf", "type": "lumina2"},
            },
            "4": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": "ae.safetensors"},
            },
            "5": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": prompt, "clip": ["3", 0]},
            },
            "6": {
                "class_type": "ConditioningZeroOut",
                "inputs": {"conditioning": ["5", 0]},
            },
            "10": {
                "class_type": "EmptySD3LatentImage",
                "inputs": {"width": width, "height": height, "batch_size": 1},
            },
            "11": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["2", 0],
                    "positive": ["5", 0],
                    "negative": ["6", 0],
                    "latent_image": ["10", 0],
                    "seed": seed,
                    "steps": steps,
                    "cfg": 1.0,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "denoise": 1.0,
                },
            },
            "12": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["11", 0], "vae": ["4", 0]},
            },
            "13": {
                "class_type": "SaveImage",
                "inputs": {"images": ["12", 0], "filename_prefix": "local_z_image_turbo"},
            },
        }
        return self._submit_and_wait(workflow, output_path, timeout_s)

    def generate_flux1_dev(
        self,
        prompt: str,
        output_path: Path | str,
        width: int = 1024,
        height: int = 1024,
        steps: int = 20,
        guidance: float = 3.5,
        seed: Optional[int] = None,
        lora_name: Optional[str] = "game_asst.safetensors",
        lora_strength: float = 0.85,
        timeout_s: int = 300,
    ) -> Path:
        """High-cohesion 20-step T2I using FLUX.1-dev (Nunchaku INT4) + optional LoRA."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if seed is None:
            seed = random.randint(1, 2**31 - 1)

        workflow = {
            "1": {
                "class_type": "NunchakuFluxDiTLoader",
                "inputs": {
                    "model_path": "svdq-int4_r32-flux.1-dev.safetensors",
                    "cache_threshold": 0.0,
                    "attention": "nunchaku-fp16",
                    "cpu_offload": "auto",
                    "device_id": 0,
                    "data_type": "bfloat16",
                },
            },
            "2": {
                "class_type": "DualCLIPLoader",
                "inputs": {
                    "clip_name1": "clip_l.safetensors",
                    "clip_name2": "t5xxl_fp8_e4m3fn.safetensors",
                    "type": "flux",
                },
            },
            "3": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": "ae.safetensors"},
            },
            "4": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": prompt, "clip": ["2", 0]},
            },
            "5": {
                "class_type": "ConditioningZeroOut",
                "inputs": {"conditioning": ["4", 0]},
            },
            "9": {
                "class_type": "FluxGuidance",
                "inputs": {"conditioning": ["4", 0], "guidance": guidance},
            },
            "10": {
                "class_type": "EmptySD3LatentImage",
                "inputs": {"width": width, "height": height, "batch_size": 1},
            },
            "11": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["1", 0],
                    "positive": ["9", 0],
                    "negative": ["5", 0],
                    "latent_image": ["10", 0],
                    "seed": seed,
                    "steps": steps,
                    "cfg": 1.0,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "denoise": 1.0,
                },
            },
            "12": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["11", 0], "vae": ["3", 0]},
            },
            "13": {
                "class_type": "SaveImage",
                "inputs": {"images": ["12", 0], "filename_prefix": "local_flux1_dev"},
            },
        }
        if lora_name is not None:
            workflow["14"] = {
                "class_type": "NunchakuFluxLoraLoader",
                "inputs": {
                    "model": ["1", 0],
                    "lora_name": lora_name,
                    "lora_strength": lora_strength,
                },
            }
            workflow["11"]["inputs"]["model"] = ["14", 0]
        return self._submit_and_wait(workflow, output_path, timeout_s)


def try_local_generate(
    prompt: str,
    output_path: Path | str,
    reference_image: Optional[Path | str] = None,
    width: int = 768,
    height: int = 768,
) -> bool:
    """Try generating locally via ComfyUI; return True on success, False if unavailable."""
    client = LocalComfyImageClient()
    if not client.is_alive():
        return False
    try:
        if reference_image is not None:
            client.generate_kontext_edit(
                prompt=prompt,
                reference_image=reference_image,
                output_path=output_path,
                width=width,
                height=height,
            )
        else:
            client.generate_z_image(
                prompt=prompt,
                output_path=output_path,
                width=width,
                height=height,
            )
        client.free_vram()
        return True
    except Exception as exc:
        print(f"[LocalComfy] Notice ({exc}). Falling back to cloud API...")
        return False

    def generate_flux1_controlnet(
        self,
        prompt: str,
        reference_image: Path | str,
        output_path: Path | str,
        controlnet_name: str = "flux1-canny-instantx.safetensors",
        control_strength: float = 0.85,
        start_percent: float = 0.0,
        end_percent: float = 0.90,
        width: int = 768,
        height: int = 768,
        steps: int = 20,
        guidance: float = 3.5,
        seed: Optional[int] = None,
        lora_name: Optional[str] = "game_asst.safetensors",
        lora_strength: float = 0.85,
        timeout_s: int = 300,
    ) -> Path:
        """Exact silhouette-locked stylization using FLUX.1-dev (Nunchaku INT4) + Canny ControlNet."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if seed is None:
            seed = random.randint(1, 2**31 - 1)
        ref_filename = self._upload_image(Path(reference_image))

        workflow = {
            "1": {
                "class_type": "NunchakuFluxDiTLoader",
                "inputs": {
                    "model_path": "svdq-int4_r32-flux.1-dev.safetensors",
                    "cache_threshold": 0.0,
                    "attention": "nunchaku-fp16",
                    "cpu_offload": "auto",
                    "device_id": 0,
                    "data_type": "bfloat16",
                },
            },
            "2": {
                "class_type": "DualCLIPLoader",
                "inputs": {
                    "clip_name1": "clip_l.safetensors",
                    "clip_name2": "t5xxl_fp8_e4m3fn.safetensors",
                    "type": "flux",
                },
            },
            "3": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": "ae.safetensors"},
            },
            "4": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": prompt, "clip": ["2", 0]},
            },
            "5": {
                "class_type": "ConditioningZeroOut",
                "inputs": {"conditioning": ["4", 0]},
            },
            "15": {
                "class_type": "FluxGuidance",
                "inputs": {"conditioning": ["4", 0], "guidance": guidance},
            },
            "6": {
                "class_type": "LoadImage",
                "inputs": {"image": ref_filename},
            },
            "7": {
                "class_type": "Canny",
                "inputs": {
                    "image": ["6", 0],
                    "low_threshold": 0.12,
                    "high_threshold": 0.35,
                },
            },
            "8": {
                "class_type": "ControlNetLoader",
                "inputs": {"control_net_name": controlnet_name},
            },
            "9": {
                "class_type": "ControlNetApplyAdvanced",
                "inputs": {
                    "positive": ["15", 0],
                    "negative": ["5", 0],
                    "control_net": ["8", 0],
                    "image": ["7", 0],
                    "strength": control_strength,
                    "start_percent": start_percent,
                    "end_percent": end_percent,
                    "vae": ["3", 0],
                },
            },
            "10": {
                "class_type": "EmptySD3LatentImage",
                "inputs": {"width": width, "height": height, "batch_size": 1},
            },
            "11": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["1", 0],
                    "positive": ["9", 0],
                    "negative": ["9", 1],
                    "latent_image": ["10", 0],
                    "seed": seed,
                    "steps": steps,
                    "cfg": 1.0,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "denoise": 1.0,
                },
            },
            "12": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["11", 0], "vae": ["3", 0]},
            },
            "13": {
                "class_type": "SaveImage",
                "inputs": {"images": ["12", 0], "filename_prefix": "local_flux1_dev_controlnet"},
            },
        }
        if lora_name is not None:
            workflow["14"] = {
                "class_type": "NunchakuFluxLoraLoader",
                "inputs": {
                    "model": ["1", 0],
                    "lora_name": lora_name,
                    "lora_strength": lora_strength,
                },
            }
            workflow["11"]["inputs"]["model"] = ["14", 0]
        return self._submit_and_wait(workflow, output_path, timeout_s)


def try_local_generate(
    prompt: str,
    output_path: Path | str,
    reference_image: Optional[Path | str] = None,
    width: int = 768,
    height: int = 768,
) -> bool:
    """Try generating locally via ComfyUI; return True on success, False if unavailable."""
    client = LocalComfyImageClient()
    if not client.is_alive():
        return False
    try:
        if reference_image is not None:
            client.generate_kontext_edit(
                prompt=prompt,
                reference_image=reference_image,
                output_path=output_path,
                width=width,
                height=height,
            )
        else:
            client.generate_z_image(
                prompt=prompt,
                output_path=output_path,
                width=width,
                height=height,
            )
        client.free_vram()
        return True
    except Exception as exc:
        print(f"[LocalComfy] Notice ({exc}). Falling back to cloud API...")
        return False

    def generate_kontext_edit(
        self,
        prompt: str,
        reference_image: Path | str,
        output_path: Path | str,
        width: int = 768,
        height: int = 768,
        steps: int = 20,
        guidance: float = 2.5,
        seed: Optional[int] = None,
        lora_name: Optional[str] = "low_poly_kontext_dev.safetensors",
        lora_strength: float = 0.85,
        timeout_s: int = 300,
    ) -> Path:
        """Semantic style transfer / view editing using FLUX.1-Kontext-dev (Nunchaku INT4)."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if seed is None:
            seed = random.randint(1, 2**31 - 1)
        ref_filename = self._upload_image(Path(reference_image))

        workflow = {
            "1": {
                "class_type": "NunchakuFluxDiTLoader",
                "inputs": {
                    "model_path": "svdq-int4_r32-flux.1-kontext-dev.safetensors",
                    "cache_threshold": 0.0,
                    "attention": "nunchaku-fp16",
                    "cpu_offload": "auto",
                    "device_id": 0,
                    "data_type": "bfloat16",
                },
            },
            "2": {
                "class_type": "DualCLIPLoader",
                "inputs": {
                    "clip_name1": "clip_l.safetensors",
                    "clip_name2": "t5xxl_fp8_e4m3fn.safetensors",
                    "type": "flux",
                },
            },
            "3": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": "ae.safetensors"},
            },
            "4": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": prompt, "clip": ["2", 0]},
            },
            "5": {
                "class_type": "ConditioningZeroOut",
                "inputs": {"conditioning": ["4", 0]},
            },
            "6": {
                "class_type": "LoadImage",
                "inputs": {"image": ref_filename},
            },
            "7": {
                "class_type": "VAEEncode",
                "inputs": {"pixels": ["6", 0], "vae": ["3", 0]},
            },
            "8": {
                "class_type": "ReferenceLatent",
                "inputs": {"conditioning": ["4", 0], "latent": ["7", 0]},
            },
            "9": {
                "class_type": "FluxGuidance",
                "inputs": {"conditioning": ["8", 0], "guidance": guidance},
            },
            "10": {
                "class_type": "EmptySD3LatentImage",
                "inputs": {"width": width, "height": height, "batch_size": 1},
            },
            "11": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["1", 0],
                    "positive": ["9", 0],
                    "negative": ["5", 0],
                    "latent_image": ["10", 0],
                    "seed": seed,
                    "steps": steps,
                    "cfg": 1.0,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "denoise": 1.0,
                },
            },
            "12": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["11", 0], "vae": ["3", 0]},
            },
            "13": {
                "class_type": "SaveImage",
                "inputs": {"images": ["12", 0], "filename_prefix": "local_kontext_int4"},
            },
        }
        if lora_name is not None:
            workflow["14"] = {
                "class_type": "NunchakuFluxLoraLoader",
                "inputs": {
                    "model": ["1", 0],
                    "lora_name": lora_name,
                    "lora_strength": lora_strength,
                },
            }
            workflow["11"]["inputs"]["model"] = ["14", 0]
        return self._submit_and_wait(workflow, output_path, timeout_s)


def try_local_generate(
    prompt: str,
    output_path: Path | str,
    reference_image: Optional[Path | str] = None,
    width: int = 768,
    height: int = 768,
) -> bool:
    """Try generating locally via ComfyUI; return True on success, False if unavailable."""
    client = LocalComfyImageClient()
    if not client.is_alive():
        return False
    try:
        if reference_image is not None:
            client.generate_kontext_edit(
                prompt=prompt,
                reference_image=reference_image,
                output_path=output_path,
                width=width,
                height=height,
            )
        else:
            client.generate_z_image(
                prompt=prompt,
                output_path=output_path,
                width=width,
                height=height,
            )
        client.free_vram()
        return True
    except Exception as exc:
        print(f"[LocalComfy] Notice ({exc}). Falling back to cloud API...")
        return False
