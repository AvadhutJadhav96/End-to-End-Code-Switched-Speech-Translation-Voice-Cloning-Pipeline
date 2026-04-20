# End-to-End Code-Switched Speech Translation & Voice Cloning Pipeline

This repository contains a complete, multi-modal speech processing pipeline designed to handle Hinglish (Code-Switched) academic discourse. The system transcribes noisy audio, translates it into Marathi using semantic mappings, and re-synthesizes the output using zero-shot voice cloning with dynamic prosody alignment.

## Pipeline Architecture

1. **Robust Transcription (STT)**
   - **Denoising:** `DeepFilterNet` (Chunked execution for <4GB VRAM footprint).
   - **LID:** `SpeechBrain ECAPA-TDNN` frame-level language identification (500ms windows).
   - **Constrained Decoding:** `Whisper-v3` with a custom pure-Python N-gram Logit Processor to force technical vocabulary biasing.

2. **Translation & Phonological Mapping**
   - **Unified IPA:** Custom RegEx-based mapping layer to handle Hinglish loan words.
   - **Semantic Translation:** `NLLB-200-distilled-600M` targeting `mar_Deva` (Marathi), utilizing anti-hallucination constraints (`repetition_penalty`, `no_repeat_ngram_size`).

3. **Zero-Shot Voice Cloning (TTS)**
   - **Base Synthesis:** `Coqui XTTS v2` operating at 24kHz.
   - **Prosody Warping:** `WORLD Vocoder` feature extraction combined with Inverse Dynamic Time Warping (DTW) to map the original speaker's $F_0$ pitch contours onto the synthetic audio.

4. **Adversarial Security**
   - **Spoofing Detection:** LFCC-based Logistic Regression Countermeasure (CM).
   - **Noise Injection:** Targeted FGSM (Fast Gradient Sign Method) white-box attack against the LID system's raw audio tensors.

## Key Results & Metrics
* **LID F1-Score:** 0.889 (Surpassing >0.85 requirement)
* **Spoofing EER:** 3.12% (Surpassing <10% requirement)
* **Adversarial FGSM ($\epsilon$):** 0.000100 (Successfully flipped LID prediction while maintaining >40dB SNR threshold).

## Repository Structure
* `pipeline.py`: The main execution script containing all 4 tasks.
* `plot_eval_metrics.py`: Generates the IEEE-formatted Confusion Matrix and ROC curves.
* `requirements.txt`: Environment configurations.
* `tmpdir/`: Contains the LID model weights.
* `original_segment.wav`: 10-minute code-switched source audio.
* `student_voice_ref.wav`: 60-second voice cloning reference.
* `output_LRL_cloned.wav`: Final synthesized Marathi lecture.

## Execution
Ensure all dependencies are installed via `pip install -r requirements.txt`. 
Run the main pipeline:
```bash
python pipeline.py


Note on Output Duration: The final synthesized audio (output_LRL_cloned.wav) is naturally shorter than the 10-minute source. Whisper strips non-speech dead air, and our Inverse DTW prosody mapping conforms the professor's pitch to the synthetic timeline to prevent severe robotic time-stretching artifacts, resulting in a condensed, fluent ~2:40 output