# Third-party notices

This repository's own source is published without a license grant.

## llama-tq

The native attribution patch is applied to
[LL4nc33/llama-tq](https://github.com/LL4nc33/llama-tq), which is distributed
under the MIT License. The upstream license and notices continue to apply to
that project and to the patched derivative used to build the runtime.

## Perplexity Decider Flash v1.3

The model and serving source are published by Perplexity AI under the Apache
License 2.0:

- <https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3>
- <https://huggingface.co/fxoz/pplx-decider-flash-v1.3-GGUF>

Model files are not included in this repository. They are downloaded by the
user from the pinned Hugging Face revisions in `assets/manifest.json`.

## Example photo

`examples/web-tower-bridge-red-bus.jpg` and the derived attribution images:

- Title: “Tower Bridge 001.jpeg”
- Author: Geraldshields11
- Source: <https://commons.wikimedia.org/wiki/File:Tower_Bridge_001.jpeg>
- License: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- Changes: resized by Wikimedia’s thumbnail service and annotated with model
  attribution overlays.

See `examples/web-tower-bridge-source.json` for machine-readable provenance.
