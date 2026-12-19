# The Mirror Test

Do video-to-spatial-audio models use the video to decide left and right? Flip the video and see whether the sound switches sides. Then try **mirror guidance**, a training-free fix:

```
v = v_empty + cfg * (v_video - v_empty) + w * (v_video - v_flipped)
```

The first model tested is [ViSAudio](https://github.com/kszpxxzmc/ViSAudio). Its code is Apache-2.0, but its weights build on MMAudio's CC BY-NC checkpoints, so this project is non-commercial.

## Where things run

| Mac (no GPU) | Colab (GPU) |
|---|---|
| `mirror.prep`: prepare phone clips | `notebooks/01_run_visaudio.ipynb` |
| `mirror.analyze`: score outputs | `mirror.guidance`: generation and mirror guidance |
| `mirror.synth`: synthetic panned audio | |

Videos, weights and generated audio live in Google Drive (`MyDrive/mirror-test/`), not in git.

Colab runs Python 3.13, but ViSAudio pins torch 2.5.1, which doesn't support it. `colab/requirements.lock.txt` pins torch 2.6.0 (CUDA 12.4) and versions of ViSAudio's other dependencies that ship Python 3.13 builds. The notebook installs ViSAudio itself with `--no-deps`.

## Mac setup

```bash
uv venv --python 3.10 && uv pip install -e ".[dev]"
.venv/bin/pytest -q                                  # the metric tests
.venv/bin/python -m mirror.synth outputs/listening   # panned noise to listen to
```

## Workflow

1. Film clips at least 8 seconds long, with one off-centre source. **Landscape** is best. Put them in `clips/raw/`.
2. `python -m mirror.prep clips/raw clips/prepared`. This applies phone rotation, trims to 8 s and writes the `_flip` copies.
3. Add each clip's position (-1 = left to +1 = right) to `clips/labels.csv`.
4. Upload `clips/prepared/` to `MyDrive/mirror-test/clips/prepared/` and run the notebook.
5. `python -m mirror.analyze <outputs folder> --labels clips/labels.csv`.

## Metric

`D` is the left/right level difference in dB, positive when the left is louder. For each clip and seed, the clip is generated as an original and as a flipped version, with the same seed:

- **video effect** = (D_orig − D_flip) / 2
- **side bias** = (D_orig + D_flip) / 2

Both are averaged over seeds. Confidence intervals are bootstrapped over clips.
