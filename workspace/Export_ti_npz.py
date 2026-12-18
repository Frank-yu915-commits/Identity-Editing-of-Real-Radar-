import glob, os, re
from collections import defaultdict
import numpy as np

ROOT = "/External22tb/tianyi/TI"                 # folders G1 ... G10
OUT = "/External22tb/tianyi/TI/ti_har_spec64.npz"
NS, NRX, NC = 256, 4, 128                     # samples/chirp, RX antennas, chirps/frame (found earlier)
KEEP = 64                                     # central Doppler bins to keep
HALF_BAND = 6                                 # range bins on each side of the tracked person

def read_iq(paths):
    """Read and concatenate DCA1000 complex files ([I0, I1, Q0, Q1] per 4 int16)."""
    raw = np.concatenate([np.fromfile(p, dtype=np.int16) for p in paths]).reshape(-1, 4)
    iq = np.empty(raw.shape[0] * 2, np.complex64)
    iq[0::2] = raw[:, 0] + 1j * raw[:, 2]
    iq[1::2] = raw[:, 1] + 1j * raw[:, 3]
    return iq

def micro_doppler(iq):
    """Return (KEEP, frames) micro-Doppler spectrogram in dB, tracking the person in range."""
    nf = iq.size // (NC * NRX * NS)
    cube = iq[: nf * NC * NRX * NS].reshape(nf, NC, NRX, NS)
    R = np.fft.fft(cube * np.hanning(NS).astype(np.float32), axis=3)[..., : NS // 2]
    R = R - R.mean(axis=1, keepdims=True)                         # remove static clutter
    win_d = np.hanning(NC).astype(np.float32)[None, :, None, None]
    D = np.fft.fftshift(np.fft.fft(R * win_d, axis=1), axes=1)
    P = (np.abs(D) ** 2).sum(axis=2)                              # (frames, Doppler, range)

    track = P.sum(axis=1).argmax(axis=1)                          # person's range bin per frame
    track = np.round(np.convolve(track, np.ones(5) / 5, mode="same")).astype(int)
    spec = np.zeros((NC, nf), np.float32)
    for f, rb in enumerate(track):
        lo, hi = max(rb - HALF_BAND, 0), min(rb + HALF_BAND + 1, P.shape[2])
        spec[:, f] = P[f, :, lo:hi].sum(axis=1)
    spec = spec[NC // 2 - KEEP // 2 : NC // 2 + KEEP // 2]        # central bins, zero velocity in the middle
    return 10 * np.log10(spec + 1e-6)

# ---- group files into recordings: (subject, action, repetition) -> [Raw_0, Raw_1, ...] ----
pat = re.compile(r"adc_data_(G\d+)_([A-Za-z ]+?)(\d+)_Raw_(\d+)\.bin$")
groups = defaultdict(list)
for p in glob.glob(f"{ROOT}/G*/*.bin"):
    m = pat.search(os.path.basename(p))
    if m:
        subj, act, rep, part = m.groups()
        act = act.replace(" ", "")   
        groups[(subj, act, int(rep))].append((int(part), p))

specs, subjects, actions, reps = [], [], [], []
for (subj, act, rep) in sorted(groups):
    paths = [p for _, p in sorted(groups[(subj, act, rep)])]
    s = micro_doppler(read_iq(paths))
    specs.append(s); subjects.append(subj); actions.append(act); reps.append(rep)

frames = sorted({s.shape[1] for s in specs})
print("recordings:", len(specs), "| frame counts found:", frames)
T = min(frames)
X = np.stack([s[:, :T] for s in specs])                          # (N, 64, T), cut to a common length

act_names = sorted(set(actions))
subj_names = sorted(set(subjects), key=lambda g: int(g[1:]))
print("actions:", act_names)
print("subject x action counts:")
for g in subj_names:
    print(f"  {g:4s}", [sum(1 for s_, a_ in zip(subjects, actions) if s_ == g and a_ == a) for a in act_names])

np.savez_compressed(OUT, spec=X, subject=np.array(subjects), action=np.array(actions),
                    rep=np.array(reps), act_names=np.array(act_names))
print("saved", OUT, X.shape)