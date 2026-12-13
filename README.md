# Spoken Memory: From a Voice to a Story

Computer Vision final project (National Chung Cheng University, Fall 2026).

An older adult tells a story in Taiwanese. Spoken Memory turns the recording into short written stories and picks matching photos from the family photo library. The family checks the text against the original audio and chooses the final photos, then exports a printable story page.

## Pipeline

```
Taiwanese audio
  → Breeze-ASR-26 (speech recognition, word timestamps, faster-whisper)
  → rule-based cleanup (pause splitting, repeated phrases, end-of-audio hallucination)
  → Qwen3-4B-Instruct, 4-bit (split into stories by topic → list facts → write draft → English scene description)
  → draft checks (drop added content, restated paragraphs, unsupported guesses)
  → Qwen3-VL-Embedding-2B (photo and text embeddings → cosine similarity → top-3 photos per story)
  → family review in a Gradio web page (edit text, choose photos)
  → export story.html + ZIP
```

The AI does the first draft. The family checks everything before anything is kept.

## Run it in Colab

Open [`Spoken_Memory_Web.ipynb`](Spoken_Memory_Web.ipynb) in Colab: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tsungi0517/spoken-memory/blob/main/Spoken_Memory_Web.ipynb)

1. Runtime → Change runtime type → **T4 GPU**.
2. Runtime → **Run all**. The notebook installs packages, loads the three models and downloads the photo library from this repository.
3. **One-click batch run (optional):** put recordings (`.mp3` / `.wav` / `.m4a`) in Google Drive `MyDrive/Spoken_Memory/audio/`. The notebook mounts Drive, processes every recording and saves one result ZIP per recording to `MyDrive/Spoken_Memory/results/`. It is off by default; set `AUTO_RUN = True` in the settings cell to turn it on.
4. The last cell prints a `gradio.live` link. Open it to record or upload audio, review the stories, choose photos and export.

`Spoken_Memory_Colab.ipynb` is the step-by-step version that prints every intermediate result (for debugging).

Both notebooks are generated from [`tools/build_nb.py`](tools/build_nb.py):

```
python tools/build_nb.py Spoken_Memory_Colab.ipynb Spoken_Memory_Web.ipynb
```

## Output

Each result ZIP contains `asr_raw.txt`, `asr_timestamps.txt`, `story.html` and `stories.json`. `stories.json` holds the stories, photo candidates with similarity scores, and `timings`: seconds for speech recognition, story splitting, each draft, photo matching, the whole pipeline, model loading and photo library embedding, plus the GPU name and audio length.

## Evaluation

Photo recommendation is measured with Precision@3 against a hand-labelled answer key: for each story, a correct top-3 photo counts 1, an acceptable one 0.5.

$$\text{Precision@3} = \frac{1}{|S|}\sum_{s \in S} \frac{\text{score of top-3 photos of } s}{3}$$

Results and timing: see the presentation slides.

The test recordings are clips of TV programmes. They are used only for internal testing and are **not** included in this repository.

## Photo library

`photo_library/photos_200_v4.zip`: 200 photos in 102 categories from Flickr and rawpixel, all under Creative Commons licences or public domain. Creator, licence and source for every photo are listed in [`photo_library/credits.csv`](photo_library/credits.csv). Some photos are CC BY-NC; use them for non-commercial purposes only.

## Models

| Step | Model |
|---|---|
| Speech recognition | [MediaTek-Research/Breeze-ASR-26](https://huggingface.co/MediaTek-Research/Breeze-ASR-26), CTranslate2 conversion [paulpengtw/faster-whisper-Breeze-ASR-26](https://huggingface.co/paulpengtw/faster-whisper-Breeze-ASR-26) |
| Story splitting and drafting | [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) (4-bit NF4) |
| Photo matching | [Qwen/Qwen3-VL-Embedding-2B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B) |

No model is trained or fine-tuned. All three are used as pretrained models.

## Team

Job assignment and ratio of participation: see the presentation slides.
