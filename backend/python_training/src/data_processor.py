import librosa
import torchaudio
import numpy as np
import soundfile as sf
import os
import torch
from sklearn.metrics.pairwise import cosine_similarity # STORY-204

# STORY-216: Define Python API for data preprocessing for training.
# STORY-217: Implement basic audio feature extraction for training data.
# STORY-209: Implement data augmentation techniques for training.
class DataProcessor:
    def __init__(self):
        print("DataProcessor: Initialized.")

    def load_audio(self, file_path, sr=None):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Audio file not found: {file_path}")
        print(f"DataProcessor: Loading audio from {file_path}...")
        # librosa.load returns audio_data (numpy array) and sample_rate
        audio, sample_rate = librosa.load(file_path, sr=sr, mono=True)
        print(f"DataProcessor: Loaded audio with sample rate {sample_rate} Hz, {len(audio)} samples.")
        return audio, sample_rate

    def resample_audio(self, audio, orig_sr, target_sr):
        if orig_sr == target_sr:
            print("DataProcessor: No resampling needed, sample rates are identical.")
            return audio
        print(f"DataProcessor: Resampling audio from {orig_sr} Hz to {target_sr} Hz...")
        resampled_audio = librosa.resample(y=audio, orig_sr=orig_sr, target_sr=target_sr)
        print(f"DataProcessor: Resampling complete. New length: {len(resampled_audio)} samples.")
        return resampled_audio

    def extract_mfccs(self, audio, sr, n_mfcc=40):
        print(f"DataProcessor: Extracting {n_mfcc} MFCCs...")
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
        print(f"DataProcessor: MFCCs extracted. Shape: {mfccs.shape}")
        return mfccs

    def extract_mel_spectrogram(self, audio, sr, n_mels=80, fmax=8000, n_fft=2048, hop_length=512):
        print(f"DataProcessor: Extracting {n_mels}-band Mel-spectrogram (n_fft={n_fft}, hop_length={hop_length})...")
        # Use torchaudio for mel-spectrogram for consistency with PyTorch training
        # Convert numpy array to torch tensor
        audio_tensor = torch.from_numpy(audio).float().unsqueeze(0) # Add batch dimension

        # Create MelSpectrogram transform
        mel_spectrogram_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr,
            n_mels=n_mels,
            f_max=fmax,
            n_fft=n_fft, 
            hop_length=hop_length 
        )
        mel_spectrogram = mel_spectrogram_transform(audio_tensor)
        print(f"DataProcessor: Mel-spectrogram extracted. Shape: {mel_spectrogram.shape}")
        return mel_spectrogram.squeeze(0).numpy() # Remove batch dim and convert to numpy

    def save_audio(self, audio, sr, file_path):
        print(f"DataProcessor: Saving audio to {file_path}...")
        sf.write(file_path, audio, sr)
        print("DataProcessor: Audio saved.")

    # STORY-204: Implement speaker similarity measurement.
    def calculate_speaker_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Calculates cosine similarity between two speaker embeddings.
        Embeddings are expected to be 1D numpy arrays.
        """
        if embedding1.shape != embedding2.shape:
            raise ValueError("Embeddings must have the same shape for similarity calculation.")
        if embedding1.ndim > 1:
            # Reshape to 1D if they are 2D (e.g., [1, dim])
            embedding1 = embedding1.flatten()
            embedding2 = embedding2.flatten()
        
        # Ensure embeddings are non-zero to avoid division by zero
        if np.linalg.norm(embedding1) == 0 or np.linalg.norm(embedding2) == 0:
            return 0.0 # Or handle as an error, depending on desired behavior
            
        similarity = cosine_similarity(embedding1.reshape(1, -1), embedding2.reshape(1, -1))[0][0]
        print(f"DataProcessor: Calculated speaker similarity: {similarity:.4f}")
        return float(similarity)

    # STORY-209: Implement data augmentation techniques for training.
    def add_noise(self, audio: np.ndarray, noise_level: float = 0.005) -> np.ndarray:
        """Adds Gaussian noise to the audio."""
        if audio.size == 0:
            return audio
        noise = np.random.randn(audio.size).astype(audio.dtype)
        augmented_audio = audio + noise_level * noise
        print(f"DataProcessor: Added Gaussian noise with level {noise_level}.")
        return augmented_audio

    def change_pitch(self, audio: np.ndarray, sr: int, n_steps: int = 4) -> np.ndarray:
        """Changes the pitch of the audio."""
        if audio.size == 0:
            return audio
        augmented_audio = librosa.effects.pitch_shift(y=audio, sr=sr, n_steps=n_steps)
        print(f"DataProcessor: Changed pitch by {n_steps} semitones.")
        return augmented_audio

    def change_speed(self, audio: np.ndarray, factor: float = 1.2) -> np.ndarray:
        """Changes the speed of the audio."""
        if audio.size == 0:
            return audio
        # librosa.effects.time_stretch changes the length of the audio. 
        # The subsequent padding/trimming ensures the output length matches the original.
        orig_len = audio.shape[-1]
        augmented_audio = librosa.effects.time_stretch(y=audio, rate=factor, n_fft=2048, hop_length=512)
        # Trim or pad to original length if needed for consistency in training batches
        if augmented_audio.shape[-1] > orig_len:
            augmented_audio = augmented_audio[..., :orig_len]
        elif augmented_audio.shape[-1] < orig_len:
            pad_width = orig_len - augmented_audio.shape[-1]
            augmented_audio = np.pad(augmented_audio, (0, pad_width), 'constant')
        
        print(f"DataProcessor: Changed speed by factor {factor}.")
        return augmented_audio