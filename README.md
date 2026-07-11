# Heritage Twin — Controlled Generative AI for Heritage Reconstruction

> 🚧 Work in progress (started July 2026)

Experimenting with **scientifically controlled image generation for cultural heritage**: instead of letting a diffusion model freely "imagine" historical buildings, this project grounds generation in documented evidence and makes hypotheses and uncertainty explicit.

## Motivation

Image generators produce visually convincing "reconstructions" of heritage sites that are historically wrong — invented towers, anachronistic materials, stylistic bias. Museums and heritage institutions cannot use images that can't be traced back to sources. This project explores a pipeline where every generated element is either **supported by a source** or **flagged as a hypothesis**.

## Case study: Agadir Oufella (Morocco)

The kasbah of Agadir Oufella (built 1540) was almost entirely destroyed by the 1960 earthquake. It is an ideal test case for evidence-grounded reconstruction:

- **Sources exist but are scattered**: pre-1960 photographs, postcards, colonial-era plans, travelers' accounts.
- **The temptation to hallucinate is real**: generic "kasbah" imagery in foundation-model training data does not match the actual site.
- **Local relevance**: Amazigh built heritage remains under-documented digitally.

## Planned pipeline

1. **Corpus** — collect a documented image corpus (photos, old postcards, plans) with per-image source metadata (CIDOC-CRM-inspired JSON, see [`corpus/metadata.example.json`](corpus/metadata.example.json)).
2. **Fine-tuning** — LoRA fine-tuning of Stable Diffusion on the corpus ([`src/finetune_lora.py`](src/finetune_lora.py)).
3. **Constrained generation** — ControlNet conditioning on plans / depth maps so generated images respect the site's real geometry.
4. **Traceability & uncertainty** — for each generated reconstruction, a "source sheet": which corpus documents support which visual elements, and which elements are speculative.

## Status

- [x] Project definition, pipeline design, case-study selection
- [ ] Corpus collection + metadata schema
- [ ] LoRA fine-tuning baseline
- [ ] ControlNet constrained generation
- [ ] Source-sheet / uncertainty documentation

## Stack

Python · PyTorch · Hugging Face `diffusers` · LoRA (`peft`) · ControlNet
