# Multimodal research

The released Valeya checkpoints use text. This track compares small multimodal backbones and keeps direct media inference distinct from an adapter that gives the text model OCR, transcripts or visual observations.

| Reference | Model-card input support | Role in the evaluation |
| --- | --- | --- |
| [OneJev 1.6](https://github.com/OmniJev/OneJev) | Text, images and video. The separate 0.8B INT8 ONNX export is [text-only](https://huggingface.co/altertable-ai/onejev1.6-0.8b-onnx-int8). | Small image and screen decision baseline. Use the native multimodal runtime for video tests. |
| [Valen-Decision 1.5](https://github.com/Valen-Team/Valen) | Text, images and video; 0.8B–27B family with box, choice and score interfaces | Small vision baseline and a public LoRA training reference. |
| [Liquid d1-omni-600M](https://huggingface.co/LiquidAI/d1-omni-600M) | Text with images or one mono audio clip, up to 30 seconds. Combined image and audio input is outside this checkpoint's API. | Lightweight local feasibility baseline. The model card describes speech training in English. |
| [Liquid d1-Omni-2B](https://huggingface.co/LiquidAI/d1-Omni-2B) | Text, images, video and audio. The LFM Open License applies. | Small candidate for a unified multimodal lane. Turkish speech needs independent validation. |
| [Cloudflare Clef-Omni](https://huggingface.co/Cloudflare/clef-omni) | Text, images, audio and video | Higher-capacity reference. Its provider's BF16 setup uses about 64 GB of accelerator memory. |

## Local feasibility probe

On Apple M4 Max with MPS, the pinned d1-omni-600M weights processed three synthetic color images, two pairs of ordered stills, and six synthetic spoken requests without generating tokens. It answered **1/3** image cases, **1/2** ordered-still cases, **2/3** English speech cases and **1/3** Turkish speech cases correctly. The speech options were in English. These small probes establish that the external input paths run locally. They do not estimate general media accuracy or validate a video decoder. [Machine-readable results](../benchmarks/d1-omni-media-smoke.json)

## Evaluation plan

- **Images:** Measure direct picture and screenshot input separately from OCR-assisted text. Use [ImageJevBench](https://benchmarkheaven.com/image-jev-bench) for a public comparison and paired examples for correct option, an answer outside the menu, and missing visual evidence.
- **Video:** Test chronological and reversed clips, event order, and whether an event is visible anywhere in the clip. Record frame sampling and decode latency. Compare image-only frame adapters with genuine video input.
- **Audio:** Compare speech-intent decisions, speech with missing details, and non-speech events. Report Turkish and English separately. Compare directly supplied audio with a transcript-based text baseline and report transcription time.
- **Across modalities:** Use the released [S1Arena-MM suite](https://arxiv.org/abs/2611.29773) for larger matched comparisons. Track full-request accuracy, calibration when probabilities are available, and p50/p95 including media preprocessing.

The next integration target is an opt-in media adapter behind the existing typed request. The local text path remains the measured latency reference for text requests.
