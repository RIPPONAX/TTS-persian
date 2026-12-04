import imageio_ffmpeg
import subprocess

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

subprocess.run([
    ffmpeg, "-y",
    "-i", r"C:\PersianTTS\reference.wav",
    "-ac", "1",
    "-ar", "24000",
    "-c:a", "pcm_s16le",
    r"C:\PersianTTS\reference_converted.wav"
], check=True)

print("Conversion successful!")
