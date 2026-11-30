import sys
import time
from pathlib import Path

import torch
from diffusers import SanaPipeline
from PIL import Image
import secrets

COURSE_CODE = (
    Path(__file__).parent
    / "production-ai-agents-for-media-generation"
    / "01-consistent-media-generation-on-serverless-gpus"
    / "code"
)
sys.path.insert(0, str(COURSE_CODE))

from common import asset_record, metrics, output_dir, write_json
from models import SANA


ENDPOINT_GPU = "Apple Silicon"


class SanaImageGenerator:
    MODEL_ID = "Efficient-Large-Model/Sana_1600M_1024px_diffusers"

    def __init__(self) -> None:
        self.pipe = self.load_pipeline()

    def load_pipeline(self) -> SanaPipeline:
        pipe = SanaPipeline.from_pretrained(
            self.MODEL_ID,
            variant="fp16",
            torch_dtype=torch.bfloat16,
        )

        pipe.vae.to(torch.bfloat16)
        pipe.text_encoder.to(torch.bfloat16)
        pipe.to(torch.float32)
        pipe.enable_model_cpu_offload()
        return pipe

    def generate_image(
        self,
        prompt: str,
        *,
        width: int = 1024,
        height: int = 1024,
        guidance_scale: float = 4.5,
        num_inference_steps: int = 20,
        seed: int = 42,
        
    ) -> Image.Image:
        result = self.pipe(
            prompt=prompt,
            height=height,
            width=width,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps,
            generator=torch.Generator(device="cpu").manual_seed(seed),
        )
        return result.images[0]

    def save_image(self, image: Image.Image, output_path: str | Path) -> Path:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        image.save(destination)
        return destination

def main() -> None:
    prompt = (
        "A storybook illustration of a brass telescope glowing on snow under a starry night sky, "
        "a small decorated tree and wrapped presents, warm colors, no people, no text"
    )

    cartoon_character_prompts = [
        "Full-body 3D animated character of a young boy with tousled auburn hair, big expressive green eyes, and a warm smile, wearing a tilted red cap, a cream shirt, an open rust-orange vest, dark olive shorts, and worn canvas sneakers. Standing on a dusty trail with rocky hills and soft teal sky in the background, subsurface scattering on skin, soft rim lighting, 8k render style.",
        "Stylized 3D character of a wise barn owl wearing round brass spectacles, a tiny tweed waistcoat, and a leather satchel strap across its feathers. Holding an open glowing blueprint scroll, warm candlelit study backdrop with soft bokeh, rich feather and metal textures, studio lighting, crisp depth of field.",
        "Chubby, gentle-faced snow yeti with soft periwinkle and white fur, small rounded horns, and a knitted mustard-yellow scarf. Sitting in a snowy pine clearing with falling snowflakes, warm golden sunlight filtering through trees, tactile fur shading, expressive Pixar-inspired character design.",
        "Dynamic 2D vector-cel-shaded cartoon character of a teenager riding a compact scooter, wearing oversized headphones, a color-blocked windbreaker in cobalt blue and coral, and a messenger bag. Bold clean ink outlines, flat vibrant colors with crisp cel shadows, halftone dot accent background, energetic comic book aesthetic.",
        "Expressive 2D cartoon illustration of an older mechanic with silver sideburns, oil-smudged overalls, a welding visor pushed up on the forehead, and one prosthetic mechanical arm. Leaning against a wrench with a confident grin, warm amber workshop tones, hand-drawn ink linework, graphic novel character sheet style.",
        "Agile 2D cartoon character of a red panda with a bushy ringed tail, wearing a leaf-green poncho and carrying a bamboo staff. Mid-leap pose with a playful smirk, lush misty mountain backdrop in soft watercolor washes, expressive eyes, clean line art.",
        "Vintage 1930s rubber-hose cartoon character of a cheerful mouse wearing a tall chef hat and polka-dot apron, holding a towering frosted cake. Cream-and-sepia vintage film texture, bold black ink outlines, pie-cut eyes, nostalgic golden-age animation style.",
        "Cozy storybook cartoon character of a round-bellied tortoise wearing round wire glasses and a floral apron, pouring steaming herbal tea from a ceramic teapot. Soft gouache brush textures, warm pastel greens and terracotta hues, gentle afternoon window light, children's book illustration style.",
        "Stylized cartoon character of a cool chameleon wearing tinted neon sunglasses, a bomber jacket with geometric patches, and chunky headphones over a portable synthesizer. Vibrant magenta, cyan, and deep indigo palette, crisp rim highlights, 1980s retro-futuristic illustration style.",
        "Adorable translucent blue water-droplet character with rosy cheeks, tiny leaf boots, and an umbrella made from a lotus petal. Balanced on a dewy green blade of grass, sparkling light refraction, soft bokeh garden background, whimsical fantasy illustration."
    ]
    
    generator = SanaImageGenerator()
    # image = generator.generate_image(prompt)
    # saved_path = generator.save_image(image, "sana_mac_output3.png")
    # print(f"Saved image to {saved_path.resolve()}")

    folder = output_dir(None)
    paths, latencies = [], []
    for index in range(10):
        start = time.perf_counter()
        # image = generator.generate_image(prompt, seed=secrets.randbelow(2**32))
        image = generator.generate_image(cartoon_character_prompts[index], seed=secrets.randbelow(2**32))
        latencies.append(round(time.perf_counter() - start, 3))
        saved_path = generator.save_image(image, folder / f"asset-{index:03d}.png")
        paths.append(saved_path)

    hashes = [asset_record(path)["sha256"] for path in paths]

    m = metrics(
        {"model": generator.MODEL_ID, "prompt": prompt, "seed": 7, "params": SANA.params},
        mode="endpoint",
    )
    m["env"]["gpu"] = ENDPOINT_GPU
    m["latency_s"] = latencies
    m["assets"] = [asset_record(path) for path in paths]
    m["status"] = "completed"
    write_json(folder / "metrics.json", m)
    print(folder / "metrics.json")

if __name__ == "__main__":
    main()

