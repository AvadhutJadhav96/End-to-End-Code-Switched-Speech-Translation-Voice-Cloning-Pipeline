import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pyworld as pw
import os

# --- Configurations for IEEE format ---
plt.rcParams['figure.figsize'] = (8, 3)
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 10

def plot_spectrogram(audio_path, out_file="spectrogram.png"):
    if not os.path.exists(audio_path): return
    y, sr = librosa.load(audio_path, sr=None, duration=5.0) # Just 5 seconds
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    
    plt.figure()
    librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='hz', cmap='magma')
    plt.colorbar(format='%+2.0f dB')
    plt.title('Spectrogram of Denoised Code-Switched Audio')
    plt.tight_layout()
    plt.savefig(out_file)
    plt.close()
    print(f"Saved {out_file}")

def plot_waveform_fgsm(clean_path, adv_path, out_file="fgsm_waveform.png"):
    if not os.path.exists(clean_path) or not os.path.exists(adv_path): return
    y_clean, sr = librosa.load(clean_path, sr=16000, duration=0.05) # Just 50ms to see the waves
    y_adv, _ = librosa.load(adv_path, sr=16000, duration=0.05)
    
    t = np.linspace(0, len(y_clean)/sr, len(y_clean))
    
    plt.figure()
    plt.plot(t, y_clean, label='Original Audio', alpha=0.8, color='blue')
    plt.plot(t, y_adv, label='Adversarial Audio (FGSM)', alpha=0.6, color='red', linestyle='dashed')
    plt.title('Waveform Comparison: Clean vs. Adversarial ($\epsilon=0.0001$)')
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_file)
    plt.close()
    print(f"Saved {out_file}")

def plot_pitch_contour(orig_path, synth_path, out_file="dtw_pitch.png"):
    if not os.path.exists(orig_path) or not os.path.exists(synth_path): return
    y_orig, sr_orig = librosa.load(orig_path, sr=22050, duration=4.0)
    y_synth, sr_synth = librosa.load(synth_path, sr=22050, duration=4.0)
    
    _f0_orig, t_orig = pw.dio(y_orig.astype(np.float64), sr_orig)
    f0_orig = pw.stonemask(y_orig.astype(np.float64), _f0_orig, t_orig, sr_orig)
    
    _f0_synth, t_synth = pw.dio(y_synth.astype(np.float64), sr_synth)
    f0_synth = pw.stonemask(y_synth.astype(np.float64), _f0_synth, t_synth, sr_synth)
    
    plt.figure()
    # Mask out zeros (unvoiced segments) for a cleaner plot
    f0_orig[f0_orig == 0] = np.nan
    f0_synth[f0_synth == 0] = np.nan
    
    plt.plot(t_orig, f0_orig, label='Original $F_0$ (Professor)', color='gray', linewidth=2)
    plt.plot(t_synth, f0_synth, label='Warped $F_0$ (Output)', color='blue', linewidth=2, alpha=0.8)
    plt.title('Inverse DTW Prosody Alignment ($F_0$ Contours)')
    plt.xlabel('Time (s)')
    plt.ylabel('Frequency (Hz)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_file)
    plt.close()
    print(f"Saved {out_file}")

if __name__ == "__main__":
    print("Generating IEEE formatted plots...")
    plot_spectrogram("denoised_segment.wav")
    plot_waveform_fgsm("original_segment.wav", "adversarial_segment.wav")
    plot_pitch_contour("original_segment.wav", "output_LRL_cloned.wav")