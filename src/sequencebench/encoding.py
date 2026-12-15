"""DNA strings ko model ke input mein badalna.

Kyun one-hot, aur A=1/C=2/G=3/T=4 kyun nahi
-------------------------------------------
Numbers mein order aur distance hota hai. Agar T=4 aur A=1 likh dein to model
ko yeh jhoot milta hai ki T "bada" hai A se, aur C aur G paas paas hain. Chaar
bases sirf alag categories hain -- na bada chhota, na koi paas door. One-hot
chaaron ko barabar distance par rakhta hai, to koi jhoota relationship nahi
jata.

Shape (n, 4, L) kyun, flat (n, 4*L) kyun nahi
---------------------------------------------
CNN ko 4 channels chahiye L positions ke upar; ridge aur trees ko flat vector.
Encoding ek hi rehti hai aur flatten() se flat ban jati hai, isliye har model
bilkul wahi input dekhta hai. Agar har model apna encoding banata, to unke
scores ka farq models ka farq na reh kar features ka farq ban jata.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BASES = ("A", "C", "G", "T")
BASE_INDEX = {b: i for i, b in enumerate(BASES)}


def one_hot(sequences: pd.Series | list[str], length: int | None = None) -> np.ndarray:
    """DNA sequences ko one-hot karo -> shape (n, 4, L).

    Unknown characters (N waghera) saare-zero column bante hain, kisi base ka
    guess nahi. Model ko "pata nahi" batana behtar hai bajaye galat jawab ke.
    """
    seqs = list(sequences)
    if length is None:
        length = len(seqs[0]) if seqs else 0

    out = np.zeros((len(seqs), len(BASES), length), dtype=np.float32)
    for row, seq in enumerate(seqs):
        for pos, base in enumerate(seq[:length]):
            idx = BASE_INDEX.get(base)
            if idx is not None:
                out[row, idx, pos] = 1.0
    return out


def flatten(encoded: np.ndarray) -> np.ndarray:
    """(n, 4, L) -> (n, 4*L), un models ke liye jinhein plain vector chahiye."""
    return encoded.reshape(encoded.shape[0], -1)


def decode(encoded_row: np.ndarray) -> str:
    """Ek one-hot row ko wapas string banao -- debugging aur sanity check ke liye."""
    letters = []
    for pos in range(encoded_row.shape[1]):
        column = encoded_row[:, pos]
        letters.append(BASES[int(column.argmax())] if column.sum() else "N")
    return "".join(letters)


def position_features(df: pd.DataFrame) -> np.ndarray:
    """Azimuth ke do non-sequence features, roughly [0, 1] mein scaled.

    Abhi off hai. Yahan isliye rakha hai ke baad mein feature-ablation wala
    extension ek config change ho, poora rewrite nahi.
    """
    pct = df["percent_peptide"].fillna(df["percent_peptide"].median()).to_numpy()
    cut = df["cut_position"].fillna(df["cut_position"].median()).to_numpy()
    cut_scaled = cut / (np.nanmax(cut) if np.nanmax(cut) else 1.0)
    return np.column_stack([pct / 100.0, cut_scaled]).astype(np.float32)
