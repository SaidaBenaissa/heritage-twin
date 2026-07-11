"""LoRA fine-tuning of Stable Diffusion on the heritage corpus.

Status: skeleton — wraps the standard diffusers LoRA text-to-image training
recipe. Designed to run on a free Colab T4 GPU.

Usage (once the corpus is in place):
    python finetune_lora.py --corpus ../corpus/images --output ../models/heritage-lora
"""

import argparse
import json
from pathlib import Path

BASE_MODEL = "stabilityai/stable-diffusion-2-1-base"
RESOLUTION = 512
LORA_RANK = 8
LEARNING_RATE = 1e-4
MAX_TRAIN_STEPS = 1500


def load_corpus(corpus_dir: Path):
    """Load images and their source metadata.

    Every image MUST have a sibling .json metadata file (see
    corpus/metadata.example.json). Images without documented provenance are
    rejected: traceability is the whole point of this project.
    """
    items = []
    for img in sorted(corpus_dir.glob("*.jpg")):
        meta_path = img.with_suffix(".json")
        if not meta_path.exists():
            raise FileNotFoundError(
                f"{img.name} has no metadata file — undocumented images are not allowed in the corpus"
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        caption = build_caption(meta)
        items.append({"image": img, "caption": caption, "meta": meta})
    return items


def build_caption(meta: dict) -> str:
    """Build a training caption from source metadata (not from imagination)."""
    depicts = meta.get("depicts", {})
    parts = [
        depicts.get("site", "heritage site"),
        f"as shown in a {meta.get('type', 'document')} dated {meta.get('date_of_source', 'unknown')}",
    ]
    if depicts.get("elements"):
        parts.append("showing " + ", ".join(depicts["elements"]))
    return ", ".join(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    items = load_corpus(args.corpus)
    print(f"Corpus: {len(items)} documented images")

    # TODO: plug into diffusers' train_text_to_image_lora recipe
    # (accelerate + peft). Next step of the project.
    raise SystemExit("Training loop not implemented yet — corpus collection first.")


if __name__ == "__main__":
    main()
