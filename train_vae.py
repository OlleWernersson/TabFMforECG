# This script is to show training architecture and hyperparameters.

import math
from pathlib import Path
import h5py
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from ecgxai.network.causalcnn.decoder import CausalCNNVDecoder
from ecgxai.network.causalcnn.encoder import CausalCNNVEncoder
from ecgxai.systems.VAE_system import GaussianVAE
from ecgxai.utils.loss import BaseLoss, CombinedLoss, KLDivergence

DATASET = 'ptbxl'
INPUT = ''
SEED = 0
OUTPUT = ''
BATCH_SIZE = 128
MAX_EPOCHS = 200
DEVICE = 'cuda'

class GaussianReconLoss(BaseLoss):
    def __init__(self):
        super().__init__(reduction='mean')

    @property
    def input_args(self):
        return ['x', 'reconstruction_mean', 'reconstruction_std']

    def __call__(self, output):
        x, mean, std = (output[key] for key in self.input_args)
        std = torch.clamp(std, min=0.1)
        loss = (0.5 * math.log(2 * math.pi) + torch.log(std) + 0.5 * ((x - mean) / std).pow(2)).flatten(1).sum(dim=1)
        return self.apply_reduction(loss), {}

def load_splits():
    with h5py.File(INPUT, 'r') as h5:
        signal_key = 'signals'
        folds = h5['strat_fold'][:]
        # Splits for PTB-XL and MIMIC-IV
        if DATASET == 'ptbxl':
            train, val = (folds >= 1) & (folds <= 8), folds == 9
        elif DATASET == 'mimic':
            train = (folds >= 0) & (folds <= 17)
            val = (folds == 18) & (h5['ecg_no_within_stay'][:] == 0)
    return signal_key, np.flatnonzero(train), np.flatnonzero(val)

def load_tensor(signal_key, indices):
    data = torch.empty((len(indices), 12, 600), dtype=torch.float32)
    with h5py.File(INPUT, 'r') as h5:
        for start in range(0, len(indices), 10000):
            chunk = np.asarray(h5[signal_key][indices[start:start + 10000]], dtype=np.float32)
            chunk -= chunk.mean(axis=1, keepdims=True)
            data[start:start + len(chunk)] = torch.from_numpy(chunk.transpose(0, 2, 1))
    return data

def build_model():
    encoder_params = dict(in_channels=12, channels=128, depth=7, reduced_size=64, out_channels=32, kernel_size=5, dropout=0.3, softplus_eps=1e-4, sd_output=True)
    decoder_params = dict(k=32, width=600, in_channels=64, channels=128, depth=7, out_channels=12, kernel_size=5, gaussian_out=True, softplus_eps=1e-4, dropout=0)
    encoder = CausalCNNVEncoder(**encoder_params)
    decoder = CausalCNNVDecoder(**decoder_params)
    for layer in decoder.modules():
        if isinstance(layer, nn.ConvTranspose1d):
            layer.padding = (0,)
            layer.output_padding = (0,)
    recon_loss = GaussianReconLoss()
    kl_loss = KLDivergence(reduction='mean', std_is_log=False)
    model = GaussianVAE(encoder_class=encoder, decoder_class=decoder, loss=CombinedLoss([recon_loss, kl_loss], ['+'], [1, 16]), lr=1e-3, std_is_log=False)
    return model, recon_loss, kl_loss, encoder_params, decoder_params

def run_epoch(model, loader, recon_loss, kl_loss, beta, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total, samples, bad_batches = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x in loader:
            x = x.to(DEVICE)
            if training:
                optimizer.zero_grad(set_to_none=True)
            output = model(x)
            reconstruction, _ = recon_loss(output)
            kl, _ = kl_loss(output)
            loss = reconstruction + beta * kl
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite VAE loss')
            if training:
                loss.backward()
                norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(norm):
                    bad_batches += 1
                    if bad_batches >= 5:
                        raise FloatingPointError('Five batches with non-finite gradients')
                    continue
                optimizer.step()
            total += loss.item() * len(x)
            samples += len(x)
    return total / samples

def main():
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True
    signal_key, train_idx, val_idx = load_splits()
    train, val = load_tensor(signal_key, train_idx), load_tensor(signal_key, val_idx)
    global_std = torch.std(train).item()
    train.div_(global_std)
    val.div_(global_std)
    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    val_loader = DataLoader(val, batch_size=BATCH_SIZE)
    model, recon_loss, kl_loss, encoder_params, decoder_params = build_model()
    model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2, eps=1e-8)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    best_loss, bad_epochs = math.inf, 0
    Path(OUTPUT).parent.mkdir(parents=True, exist_ok=True)
    #print(f'{DATASET}: {len(train_idx)} train, {len(val_idx)} validation, device={DEVICE}')
    for epoch in range(MAX_EPOCHS):
        beta = 4 + 12 * math.sin(epoch * math.pi / 40) if epoch < 20 else 16
        train_loss = run_epoch(model, train_loader, recon_loss, kl_loss, beta, optimizer)
        with torch.inference_mode():
            val_loss = run_epoch(model, val_loader, recon_loss, kl_loss, beta)
        #print(f'Epoch {epoch + 1:3d}: beta={beta:.2f} train={train_loss:.3f} val={val_loss:.3f}')
        if epoch < 20:
            continue
        scheduler.step(val_loss)
        if val_loss < best_loss:
            best_loss, bad_epochs = val_loss, 0
            torch.save(dict(model_state_dict=model.state_dict(), global_std=global_std, encoder_params=encoder_params, decoder_params=decoder_params), OUTPUT)
        else:
            bad_epochs += 1
        if bad_epochs >= 10:
            break
    #print(f'Saved best model to {OUTPUT} (validation loss {best_loss:.3f})')

if __name__ == '__main__':
    main()
