import argparse, torch, os
from diffusers import FluxPipeline

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="black-forest-labs/FLUX.1-dev")
    p.add_argument("--prompt", required=True)
    p.add_argument("--negative", default="low quality, blurry, artifacts")
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--guidance", type=float, default=3.5)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="flux_out.png")
    p.add_argument("--offload", action="store_true", help="Enable CPU offload")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else (
        torch.float16 if device == "cuda" else torch.float32)

    pipe = FluxPipeline.from_pretrained(args.model, torch_dtype=dtype, use_safetensors=True)
    pipe = pipe.to(device)

    try:
        pipe.enable_xformers_memory_efficient_attention()
    except Exception:
        pass

    if args.offload:
        pipe.enable_model_cpu_offload()

    g = torch.Generator(device=device).manual_seed(args.seed)

    img = pipe(
        prompt=args.prompt,
        negative_prompt=args.negative,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        width=args.width,
        height=args.height,
        generator=g
    ).images[0]

    img.save(args.out)
    print("✅ Saved:", os.path.abspath(args.out))

if __name__ == "__main__":
    main()
