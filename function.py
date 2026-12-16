import os
import numpy as np
import torch
from scipy.linalg import sqrtm
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModel


def ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path)
    return path


def _band_energy_1d(x_1d, fs, f_lo, f_hi):
    x = np.asarray(x_1d, dtype=float)
    n = x.size
    if n < 4:
        return 0.0
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    spec = np.abs(np.fft.rfft(x)) ** 2
    mask = (freqs >= f_lo) & (freqs < f_hi)
    if not np.any(mask):
        return 0.0
    return float(spec[mask].sum())


def compute_band_lateralization(eeg_win, fs=128, f_lo=13.0, f_hi=30.0):
    eeg = np.asarray(eeg_win, dtype=float)
    if eeg.ndim != 2:
        eeg = eeg.reshape(eeg.shape[0], -1)
    channels = eeg.shape[0]
    left_idx = slice(0, max(1, channels // 3))
    right_idx = slice(max(2, 2 * channels // 3), channels)
    left_mean = np.mean(eeg[left_idx, :], axis=0)
    right_mean = np.mean(eeg[right_idx, :], axis=0)
    left_power = _band_energy_1d(left_mean, fs, f_lo, f_hi)
    right_power = _band_energy_1d(right_mean, fs, f_lo, f_hi)
    return float((right_power - left_power) / (right_power + left_power + 1e-8))


def compute_kurtosis(x_1d):
    x = np.asarray(x_1d, dtype=float).reshape(-1)
    if x.size < 4:
        return 0.0
    mu = np.mean(x)
    sigma = np.std(x) + 1e-8
    return float(np.mean(((x - mu) / sigma) ** 4))


def build_eeg_prompt(eeg_win, fs=128):
    channels = eeg_win.shape[0]
    left_idx = slice(0, max(1, channels // 3))
    right_idx = slice(max(2, 2 * channels // 3), channels)

    power_ch = np.mean(np.square(eeg_win), axis=1)
    l_pow = np.mean(power_ch[left_idx])
    r_pow = np.mean(power_ch[right_idx])
    hemi_li = float((l_pow - r_pow) / (l_pow + r_pow + 1e-8))

    x_mean = eeg_win.mean(axis=0)
    freqs = np.fft.rfftfreq(len(x_mean), d=1.0 / fs)
    spec = np.abs(np.fft.rfft(x_mean)) ** 2

    def band_energy(f_lo, f_hi):
        mask = (freqs >= f_lo) & (freqs < f_hi)
        return float(spec[mask].sum())

    band_energies = {
        'delta': band_energy(1, 4),
        'theta': band_energy(4, 8),
        'alpha': band_energy(8, 13),
        'beta': band_energy(13, 30),
        'gamma': band_energy(30, 45),
    }
    total_energy = sum(band_energies.values()) + 1e-8
    rel_power = {k: v / total_energy for k, v in band_energies.items()}

    alpha_li = compute_band_lateralization(eeg_win, fs=fs, f_lo=8.0, f_hi=13.0)
    beta_li = compute_band_lateralization(eeg_win, fs=fs, f_lo=13.0, f_hi=30.0)
    kurtosis = compute_kurtosis(x_mean)

    return (
        f"TD: kurtosis={kurtosis:.4f}. "
        f"SD: alpha_LI={alpha_li:.4f}; beta_LI={beta_li:.4f}; hemi_LI={hemi_li:.4f}. "
        f"FD: delta={rel_power['delta']:.4f}; theta={rel_power['theta']:.4f}; beta={rel_power['beta']:.4f} "
        f"Task: Classify the attended direction from these EEG features."
    )


class DTUFeatureDataset(Dataset):
    def __init__(self, eeg_windows, labels, fs=128, lm_name='distilbert-base-uncased',
                 max_length=64, local_files_only=True):
        self.eeg_windows = eeg_windows
        self.labels = labels
        self.fs = fs

        prompts = []
        for i in range(len(eeg_windows)):
            raw_win = eeg_windows[i].squeeze(0) if eeg_windows[i].ndim == 3 else eeg_windows[i]
            prompts.append(build_eeg_prompt(raw_win, fs=self.fs))

        tokenizer = AutoTokenizer.from_pretrained(lm_name, local_files_only=local_files_only)
        lm_model = AutoModel.from_pretrained(lm_name, local_files_only=local_files_only)
        lm_model.eval()
        for param in lm_model.parameters():
            param.requires_grad = False

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        lm_model = lm_model.to(device)

        emb_list = []
        bs = 256
        with torch.no_grad():
            for start in range(0, len(prompts), bs):
                end = min(start + bs, len(prompts))
                encoded = tokenizer(
                    prompts[start:end],
                    return_tensors='pt',
                    truncation=True,
                    padding='max_length',
                    max_length=max_length,
                )
                encoded = {k: v.to(device) for k, v in encoded.items()}
                token_emb = lm_model(**encoded).last_hidden_state.float().cpu()
                emb_list.extend([token_emb[i] for i in range(token_emb.shape[0])])

        self.prompt_embeddings = emb_list

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        eeg_tensor = torch.Tensor(self.eeg_windows[index])
        label_tensor = torch.LongTensor(self.labels[index])
        text_tensor = self.prompt_embeddings[index].clone().detach()
        return eeg_tensor, text_tensor, label_tensor


def euclidean_align(data):
    cov_sum = np.einsum('ijk,ilk->jl', data, data)
    cov_mean = cov_sum / len(data)
    inv_sqrt_cov = np.linalg.inv(sqrtm(cov_mean)).real
    return np.einsum('ij,kjm->kim', inv_sqrt_cov, data)


def align_subject_eeg(data):
    mean = np.mean(data, axis=(0, 2), keepdims=True)
    std = np.std(data, axis=(0, 2), keepdims=True) + 1e-6
    normalized = (data - mean) / std
    return euclidean_align(normalized)


def save_checkpoint(args, subject_name, best_acc, val_acc, model, epoch):
    print(f'Validation acc increase ({best_acc:.6f} --> {val_acc:.6f}) in epoch ({epoch}). Saving model ...')
    save_file = args.model_save_path + subject_name + ".pt"
    ensure_dir(args.model_save_path)
    torch.save(model, save_file)


def load_checkpoint(path, subject_name):
    save_file = path + subject_name + ".pt"
    return torch.load(save_file, weights_only=False)
