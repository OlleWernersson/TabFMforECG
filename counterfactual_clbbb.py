from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import pandas as pd
import torch
from tabpfn import TabPFNClassifier
from train_vae import build_model

INPUT = 'data/ptbxl_mimic_seed0_features.csv'
DICTIONARY = 'data/ptbxl_label_dictionary.csv'
VAE_CHECKPOINT = 'MIMIC_VAE_seed0.pt'
TABPFN_CHECKPOINT = 'tabpfn-v3-classifier-v3_default.ckpt'
ECG_ID = 132
EXCLUDED_ECG_ID = 635  # CLBBB code conflicts with CRBBB in the clinical report
STEPS = 30
EPSILON = 0.05
STEP_SIZE = 0.5
MIN_STEP = 0.01
DEVICE = 'cuda'
OUTPUT = 'plots/counterfactual_clbbb'
LEADS = ('I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6')

def logit(probability):
    p = np.clip(np.asarray(probability, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p) - np.log1p(-p)

def optimize(classifier, initial, sd):
    coordinate_radii = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
    random_radii = (0.5, 1.0, 2.0, 3.0, 4.0, 6.0)
    max_random_escapes = 5

    def predict(z):
        query = np.asarray(z, dtype=np.float32).reshape(-1, 32)
        return np.asarray(classifier.predict_proba(query)[:, 1], dtype=np.float64)

    def probes(z, radius):
        candidates = np.repeat(z.astype(np.float32)[None], 64, axis=0)
        for i in range(32):
            candidates[2 * i, i] -= radius * sd[i]
            candidates[2 * i + 1, i] += radius * sd[i]
        return candidates, predict(candidates)

    def local_move(z, baseline):
        candidates, probabilities = probes(z, EPSILON)
        scores = logit(probabilities)
        gradient = (scores[1::2] - scores[::2]) / (2 * EPSILON)
        norm = float(np.linalg.norm(gradient))
        if not np.isfinite(norm):
            raise FloatingPointError('Non-finite gradient')
        if norm > 1e-12:
            step_size = STEP_SIZE
            while step_size >= MIN_STEP:
                updated = z + step_size * (gradient / norm) * sd
                probability = float(predict(updated)[0])
                if logit(probability) > logit(baseline):
                    return updated, probability, 'local_gradient'
                step_size *= 0.5
        for radius in coordinate_radii:
            queries, values = (candidates, probabilities) if radius == EPSILON else probes(z, radius)
            for i in np.argsort(-values, kind='stable'):
                if logit(values[i]) <= logit(baseline):
                    break
                updated = queries[i].astype(np.float64)
                probability = float(predict(updated)[0])
                if logit(probability) > logit(baseline):
                    return updated, probability, 'coordinate_escape'
        return None

    def random_move(z, baseline, step):
        rng = np.random.default_rng(np.random.SeedSequence([0, step]))
        directions = rng.normal(size=(64, 32))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        directions = np.stack([directions, -directions], axis=1).reshape(-1, 32)
        for radius in random_radii:
            candidates = z[None] + radius * directions * sd[None]
            values = np.concatenate([predict(batch) for batch in np.array_split(candidates, 2)])
            indices = np.unique([0, 1, len(values) // 2, int(np.argmax(values))])
            single = np.array([predict(candidates[i])[0] for i in indices])
            if not np.allclose(values[indices], single, atol=1e-8, rtol=1e-5):
                values = np.array([predict(candidate)[0] for candidate in candidates])
            for i in np.argsort(-values, kind='stable'):
                if logit(values[i]) <= logit(baseline):
                    break
                probability = float(predict(candidates[i])[0])
                if logit(probability) > logit(baseline):
                    return candidates[i], probability, 'random_escape'
        return None

    latents = [initial.copy()]
    probabilities = [float(predict(initial)[0])]
    random_escapes = 0
    print(f'Step 00/{STEPS}: P(CLBBB) = {probabilities[0]:.6g}', flush=True)
    for step in range(1, STEPS + 1):
        move = local_move(latents[-1], probabilities[-1])
        if move is None:
            if random_escapes >= max_random_escapes:
                print('Stopped: random-search budget exhausted.', flush=True)
                break
            move = random_move(latents[-1], probabilities[-1], step - 1)
        if move is None:
            print('Stopped: no improving move.', flush=True)
            break
        updated, probability, kind = move
        random_escapes += int(kind == 'random_escape')
        latents.append(updated)
        probabilities.append(probability)
        print(f'Step {step:02d}/{STEPS}: P(CLBBB) = {probability:.6g}, {kind}', flush=True)

    frames, frame_probabilities = [latents[0]], [probabilities[0]]
    for i in range(1, len(latents)):
        before, after = latents[i - 1], latents[i]
        distance = float(np.linalg.norm((after - before) / sd))
        segments = int(np.ceil(distance / 0.5)) if distance > 0.75 else 1
        for part in range(1, segments + 1):
            endpoint = part == segments
            z = after if endpoint else before + (after - before) * (part / segments)
            frames.append(z)
            frame_probabilities.append(probabilities[i] if endpoint else float(predict(z)[0]))
    return np.asarray(frames, dtype=np.float64), np.asarray(frame_probabilities)

def decode(latents):
    checkpoint = torch.load(VAE_CHECKPOINT, map_location='cpu', weights_only=False)
    vae, _, _, _, _ = build_model()
    vae.load_state_dict(checkpoint['model_state_dict'])
    vae = vae.to(DEVICE).eval()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    signals = []
    with torch.inference_mode():
        for z in latents:
            mean, _ = vae.decoder(torch.from_numpy(z[None].astype(np.float32)).to(DEVICE))
            signals.append(mean.cpu().numpy()[0] * float(checkpoint['global_std']))
    return np.asarray(signals)

def probability_label(value):
    text = f'{value:.6f}'.rstrip('0').rstrip('.')
    if 0 < value < 1 and text in ('0', '1'):
        text = f'{value:.9g}'
    return f'P(CLBBB) = {text}'

def save_figures(signals, probabilities):
    time_ms = np.arange(301) * 2
    signals = signals[:, :, 100:401]
    positions = ((0, 3, 6, 9), (1, 4, 7, 10), (2, 5, 8, 11))
    axis_height, title_space, row_gap = 1.45, 0.23, 0.18
    upper = [max(0.0, (float(signals[:, leads].max()) - 1.5) / 3) * axis_height for leads in positions]
    lower = [max(0.0, (-1.5 - float(signals[:, leads].min())) / 3) * axis_height for leads in positions]
    height = 0.55 + 3 * (axis_height + title_space) + sum(upper) + sum(lower[:-1]) + 2 * row_gap + max(0.65, lower[-1] + 0.2)
    fig, axes = plt.subplots(3, 4, figsize=(12, height), sharex=True, sharey=True)
    moving, cursor = [], height - 0.55
    for row, indices in enumerate(positions):
        bottom = cursor - title_space - upper[row] - axis_height
        for col, lead in enumerate(indices):
            ax = axes[row, col]
            ax.set_position([(1.02 + col * 2.73) / 12, bottom / height, 2.4 / 12, axis_height / height])
            ax.plot(time_ms, signals[0, lead], color='#5b3c88', lw=1.2, label=probability_label(probabilities[0]), clip_on=False)
            line, = ax.plot(time_ms, signals[-1, lead], color='#e56b32', lw=1.2, label=probability_label(probabilities[-1]), clip_on=False)
            ax.set(xlim=(0, 600), ylim=(-1.5, 1.5), xticks=[0, 200, 400, 600], yticks=np.arange(-1.5, 1.75, 0.5))
            ax.axhline(0, color='0.85', lw=0.5, zorder=0)
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_title(LEADS[lead], y=1 + upper[row] / axis_height, pad=7)
            ax.tick_params(labelsize=9)
            if col == 0:
                ax.set_ylabel('Amplitude (mV)', fontsize=11, labelpad=7)
            if row == 2:
                ax.tick_params(axis='x', pad=4)
                ax.set_xlabel('Time (ms)', fontsize=11, labelpad=5)
            moving.append((line, lead))
        cursor = bottom - lower[row] - row_gap
    legend = fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(0.5, 0.995), ncol=2, frameon=False, fontsize=11)
    Path(OUTPUT).parent.mkdir(parents=True, exist_ok=True)
    print('Saving PNG, PDF and GIF ...', flush=True)
    fig.savefig(OUTPUT + '.png', dpi=200)
    fig.savefig(OUTPUT + '.pdf')
    def update(step):
        for line, lead in moving:
            line.set_ydata(signals[step, lead])
        legend.get_texts()[1].set_text(probability_label(probabilities[step]))
    animation = FuncAnimation(fig, update, frames=len(signals), interval=150)
    animation.save(OUTPUT + '.gif', writer=PillowWriter(fps=7), dpi=90)
    plt.close(fig)
    print(f'Saved {OUTPUT}.png, {OUTPUT}.pdf and {OUTPUT}.gif', flush=True)

def main():
    torch.manual_seed(0)
    np.random.seed(0)
    data = pd.read_csv(INPUT)
    dictionary = pd.read_csv(DICTIONARY)
    features = [f'latent_mu_{i:02d}' for i in range(32)]
    z = data[features].to_numpy(dtype=np.float32)
    diagnostic = dictionary.loc[dictionary['is_diagnostic'] == 1, 'scp_code']
    has_diagnosis = data[diagnostic].to_numpy(dtype=np.uint8).sum(axis=1) > 0
    full_context = data['strat_fold'].isin(range(1, 9)).to_numpy() & has_diagnosis
    sd = z[full_context].std(axis=0)
    context = full_context & (data['ecg_id'].to_numpy() != EXCLUDED_ECG_ID)
    y = data['CLBBB'].to_numpy(dtype=np.uint8)
    initial = z[data['ecg_id'].to_numpy() == ECG_ID][0].astype(np.float64)
    print('Loading TabPFN-3 and fitting CLBBB classifier ...', flush=True)
    classifier = TabPFNClassifier(model_path=TABPFN_CHECKPOINT, device=DEVICE)
    classifier.fit(z[context], y[context])
    latents, probabilities = optimize(classifier, initial, sd)
    print(f'Decoding {len(latents)} latent states ...', flush=True)
    save_figures(decode(latents), probabilities)

if __name__ == '__main__':
    main()