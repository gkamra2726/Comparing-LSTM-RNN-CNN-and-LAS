# 2024CSB1115 — TIMIT Speech Recognition (Experiment 2)

**Submission:** RNN, LSTM, CNN Encoder–Decoder and Listen, Attend and Spell (LAS)  
**Task:** English sentence transcription from audio (speech → text)  
**Dataset:** TIMIT Acoustic-Phonetic Continuous Speech Corpus

---

## 1. Project contents
The four trained checkpoint files, comparison table and other CSVs are included are included. The TIMIT audio corpus itself is **not included** because it is a licensed dataset; use an authorized copy and comply with its licence/terms.

## 2. Environment setup

Recommended: Python 3.10–3.12 and a PyTorch/torchaudio pair built for the same version and compute platform. A CUDA GPU is recommended for speed; CPU inference is supported.

Create and activate a virtual environment:

**Windows PowerShell**
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

**Linux / macOS**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install PyTorch and torchaudio using the matching installation command for your machine from https://pytorch.org/get-started/locally/ . Then install the remaining project requirements:

```bash
pip install -r requirements.txt
```

If your environment already has a compatible PyTorch + torchaudio installation (for example, a Kaggle GPU notebook), do not reinstall them unnecessarily.

## 3. Dataset preparation

Obtain TIMIT through an authorized source and extract it. The dataset root passed to the commands below must contain the official `TRAIN/` and `TEST/` directories. The code discovers matching `.WAV` audio files and `.TXT` sentence transcripts recursively.

Example layout:

```text
TIMIT/
├── TRAIN/
│   └── ... speaker directories containing matching .WAV and .TXT files
└── TEST/
    └── ... speaker directories containing matching .WAV and .TXT files
```

For each audio file, the matching transcript must have the same basename, for example `SA1.WAV` and `SA1.TXT`. The corpus is not copied into this submission ZIP.

## 4. Test the included trained models on TIMIT TEST

This is the main evaluation command. It **loads the supplied trained checkpoints** and evaluates them on the official TIMIT `TEST/` split; it does not retrain the models.

Run from the extracted project root:

```bash
python -m src.evaluate --data "/path/to/TIMIT" --checkpoints outputs/checkpoints --out outputs/retest
```

To evaluate only one model:

```bash
python -m src.evaluate --data "/path/to/TIMIT" --checkpoints outputs/checkpoints --out outputs/retest --models lstm
```

Available model names: `rnn`, `lstm`, `cnn`, `las`.

On Windows, replace `/path/to/TIMIT` with the actual path, for example:

```powershell
python -m src.evaluate --data "D:\datasets\TIMIT" --checkpoints "outputs\checkpoints" --out "outputs\retest"
```

Optional settings:

- `--batch-size 8` (reduce to `4` if GPU memory is limited)
- `--workers 0` (safe default, especially on Windows; increase if appropriate)
- `--models rnn lstm cnn las` (default: all four)

The CSV files contain the audio path, reference transcript and model prediction for every test utterance. The JSON files contain the freshly calculated metrics. A feature cache is also created under `outputs/retest/feature_cache/` to speed up repeated evaluation.

## 5. Test one new WAV file (single-utterance inference)

Use any TIMIT-style WAV file (mono or stereo; the loader converts stereo to mono and resamples to 16 kHz):

```bash
python -m src.infer --checkpoint outputs/checkpoints/lstm_text_best.pt --audio "/path/to/audio.wav"
```

Choose another checkpoint to test another model, for example:

```bash
python -m src.infer --checkpoint outputs/checkpoints/rnn_text_best.pt --audio "/path/to/audio.wav"
python -m src.infer --checkpoint outputs/checkpoints/cnn_text_best.pt --audio "/path/to/audio.wav"
python -m src.infer --checkpoint outputs/checkpoints/las_text_best.pt --audio "/path/to/audio.wav"
```

The command prints the predicted transcript. It does not calculate WER/CER for a single WAV unless you separately provide its reference transcript.

## 6. Saved test comparison

The following results are the saved results from the experiment run packaged in this submission. WER (Word Error Rate) and CER (Character Error Rate) are error rates, so **lower is better**. Validation metrics are shown separately from held-out test metrics.

| Model | Best validation epoch | Validation WER (%) | Validation CER (%) | Test checkpoint epoch | Test WER (%) | Test CER (%) | Test loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNN | 55 | 72.10 | 35.64 | 52 | 74.33 | 37.81 | 1.2288 |
| LSTM | 54 | 49.75 | 18.86 | 50 | **61.70** | **26.88** | 1.1828 |
| CNN Encoder–Decoder | 51 | 61.09 | 40.71 | 51 | 81.19 | 55.45 | 1.2978 |
| LAS | 51 | **47.10** | 29.57 | 51 | 74.82 | 49.27 | **1.1764** |

Additional information (parameter count and training time) is in `MODEL_COMPARISON.md` and `MODEL_COMPARISON.csv`.

**Interpretation:** LSTM achieved the best held-out test transcription performance, with the lowest test WER (61.70%) and CER (26.88%). LAS had the lowest test loss (1.1764), but not the lowest WER/CER. LAS had the lowest validation WER, while LSTM had the lowest validation CER. The test set is the final comparison; validation results are not test results.

**Checkpoint/history note:** The supplied RNN and LSTM history files have their minimum validation selection scores at epochs 55 and 54, while their test-metrics JSON files record checkpoint epochs 52 and 50. This discrepancy exists in the provided run outputs and is retained transparently in the report and comparison table.

## 7. Sample test predictions

The saved per-utterance prediction files are under `outputs/results/`. For the first listed test utterance, the reference transcript is:

> she had your dark suit in greasy wash water all year

The saved predictions are:

| Model | Prediction |
|---|---|
| RNN | `s had your dark suit in greasy wash water all year` |
| LSTM | `she had your dark suit in greasy wash water all year` |
| CNN Encoder–Decoder | `she had your dark suit in greasy wash water all year` |
| LAS | `she had your dark suit in greasy wash water all year` |

For the complete sample-by-sample results, see `outputs/results/{model}_text_test_predictions.csv`.

## 8. Training / reproducibility

The training script is available if you want to train from scratch (this is optional; the trained weights are already included):

```bash
python -m src.train --data "/path/to/TIMIT" --model lstm --target text --epochs 60 --batch-size 8 --lr 0.001 --patience 8 --min-delta 0.001 --out outputs/checkpoints --results outputs/results
```

Replace `lstm` with `rnn`, `cnn` or `las` to train another architecture. To regenerate the comparison from test metric JSON files:

```bash
python -m src.compare --results outputs/results --targets text
```

The packaged experiment records a maximum of 60 epochs. Training may stop earlier due to early stopping. Training from scratch is not required to test the supplied checkpoints.

## 9. Method summary

- Audio is converted to mono where required and resampled to 16 kHz.
- 80-dimensional log-Mel spectrogram features are extracted using a 400-sample window (25 ms) and 160-sample hop (10 ms), followed by per-utterance normalization.
- Light SpecAugment is applied to training features only.
- Text is normalized to lowercase letters, apostrophes and spaces.
- RNN and LSTM use bidirectional encoders with CTC; CNN Encoder–Decoder uses a 2-D CNN, BiGRU encoder and attention-based GRU decoder; LAS uses a pyramidal BiLSTM Listener and attention-based LSTM Speller.
- Checkpoint selection uses validation WER + 0.25 × CER. WER is word-level and CER is character-level (spaces excluded).


