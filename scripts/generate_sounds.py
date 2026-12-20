"""
Akustik caydirma ses havuzu ureticisi (44.1 kHz, 16-bit PCM, 3.5 sn).

44.1 kHz ornekleme hizinda Nyquist siniri 22.05 kHz oldugundan fiziksel
olarak ultrasonik (>20 kHz) icerik iddia edilmez; bunun yerine standart
USB hoparlorlerin tam verimle uretebildigi, aliskanlik karsiti 3 farkli
akustik profil uretilir:
  - predator_roar.wav   : Dusuk frekansli yirtici kukreme / hirlama harmonikleri
  - distress_call.wav   : Duzensiz ritimli yuksek perdeli alarm / tehlike cagrisi
  - high_freq_sweep.wav : 5 kHz - 17.5 kHz arasi hizli frekans taramasi (Nyquist ici)
"""
import os
import wave
import numpy as np

SR = 44100
DUR = 3.5


def _write_wav(path, sig):
    sig = np.asarray(sig, dtype=np.float64)
    peak = np.max(np.abs(sig)) or 1.0
    sig = 0.88 * sig / peak
    pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def make_predator_roar():
    t = np.linspace(0.0, DUR, int(SR * DUR), endpoint=False)
    rng = np.random.default_rng(42)
    # Iki kademeli kukreme zarfi (0.0-1.6s ve 1.8-3.4s)
    env = (
        np.exp(-((t - 0.75) / 0.52) ** 2) * (t < 1.65)
        + 0.95 * np.exp(-((t - 2.55) / 0.58) ** 2) * (t >= 1.70)
    )
    # Temel frekans 145 Hz -> 82 Hz kayar + 28 Hz girtlak titremesi
    f0 = 145.0 - 45.0 * (t / DUR) + 14.0 * np.sin(2 * np.pi * 1.4 * t)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    harmonics = (
        1.00 * np.sin(phase)
        + 0.65 * np.sin(2.0 * phase)
        + 0.42 * np.sin(3.0 * phase)
        + 0.25 * np.sin(4.5 * phase)
    )
    growl_mod = 0.65 + 0.35 * np.sin(2 * np.pi * 27.0 * t)
    # Basit dusuk geciren gurultu (hava/hirlama dokusu)
    noise = rng.normal(0.0, 1.0, size=t.shape)
    kernel = np.ones(24) / 24.0
    rumble = np.convolve(noise, kernel, mode="same")
    return env * (0.72 * harmonics * growl_mod + 0.45 * rumble)


def make_distress_call():
    t = np.linspace(0.0, DUR, int(SR * DUR), endpoint=False)
    sig = np.zeros_like(t)
    # Duzensiz aralikli 7 keskin tehlike/alarm cagrisi (aliskanlik karsiti)
    bursts = [
        (0.08, 0.26, 2900, 1750),
        (0.42, 0.22, 3400, 2100),
        (0.76, 0.30, 2600, 1450),
        (1.30, 0.24, 3700, 2200),
        (1.68, 0.28, 3100, 1600),
        (2.25, 0.25, 3900, 2350),
        (2.68, 0.45, 2800, 1300),
    ]
    for start, dur, f_hi, f_lo in bursts:
        mask = (t >= start) & (t < start + dur)
        lt = t[mask] - start
        u = lt / dur
        env = np.sin(np.pi * u) ** 0.7
        freq = f_hi + (f_lo - f_hi) * (u ** 1.3) + 180.0 * np.sin(2 * np.pi * 22.0 * lt)
        ph = 2 * np.pi * np.cumsum(freq) / SR
        sig[mask] += env * (0.75 * np.sin(ph) + 0.35 * np.sin(2 * ph) + 0.15 * np.sin(3 * ph))
    return sig


def make_high_freq_sweep():
    t = np.linspace(0.0, DUR, int(SR * DUR), endpoint=False)
    # 5 kHz <-> 17.5 kHz hizli tarama (44.1 kHz Nyquist = 22.05 kHz altinda!)
    # 6 kisa darbe (surekli sinusten cok daha caydirici)
    pulse_env = (0.5 + 0.5 * np.sin(2 * np.pi * 2.3 * t)) ** 1.5
    fade = np.minimum(1.0, t / 0.08) * np.minimum(1.0, (DUR - t) / 0.08)
    sweep_f = 11250.0 + 6250.0 * np.sin(2 * np.pi * 3.1 * t)
    ph = 2 * np.pi * np.cumsum(sweep_f) / SR
    return fade * pulse_env * np.sin(ph)


def main():
    os.makedirs("sounds", exist_ok=True)
    specs = [
        ("sounds/predator_roar.wav", make_predator_roar()),
        ("sounds/distress_call.wav", make_distress_call()),
        ("sounds/high_freq_sweep.wav", make_high_freq_sweep()),
    ]
    for path, sig in specs:
        _write_wav(path, sig)
        # FFT baskin frekans bandi dogrulamasi
        fft_mag = np.abs(np.fft.rfft(sig))
        freqs = np.fft.rfftfreq(len(sig), 1.0 / SR)
        peak_hz = freqs[int(np.argmax(fft_mag))]
        max_99_hz = freqs[int(np.searchsorted(np.cumsum(fft_mag**2), 0.99 * np.sum(fft_mag**2)))]
        print(f"[OK] {path:<28} {os.path.getsize(path)/1024:>6.1f} KB | "
              f"sure={DUR:.1f}s | tepe={peak_hz:>7.1f} Hz | %99 enerji <={max_99_hz:>7.1f} Hz")


if __name__ == "__main__":
    main()
