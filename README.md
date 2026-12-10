# Tabular foundation models for automatic ECG diagnostic using latent representations

This repository is the official implementation of "Tabular foundation models for automatic ECG diagnostic using latent representations"

## Requirements

This repository has three requirements files, "requirements.txt" which will be enough to run the demo on creating median beats, "requirements-train_vae.txt" which is mostly there to document what libraries and their version were used for training VAEs, and "requirements-counterfactual.txt" which is for the counterfactual script. 

To run "counterfactual_clbbb.py" you will need TabPFN-3 [Download checkpoint](https://huggingface.co/Prior-Labs/tabpfn_3/resolve/main/tabpfn-v3-classifier-v3_default.ckpt)

and "MIMIC_VAE_seed0.pt" [Download checkpoint](https://github.com/OlleWernersson/Tabular-foundation-models-for-automatic-ECG-diagnostic-using-latent-representations/releases/latest/download/MIMIC_VAE_seed0.pt)

## Training

This repository comes with one pretrained model "MIMIC_VAE_seed0.pt" which is one of the 30 VAEs used in the paper. 

The script "train_vae.py" is to show how the VAEs were trained with specific architecture and hyperparameters and requirements etc.

To train your own VAE you will need GPU access and many median beats. 

## Evaluation

The "evaluate_ptbxl.py" script shows how the macro-AUROC is calculated for PTB-XL and its subclasses using the already trained "MIMIC_VAE_seed0.pt"'s latents. It is possible to run this script with CPU for LogReg and XGBoost and you can fast see that it gives similar results to what can be seen in Figure 3 in teh paper, but TabPFN-3 and TabFM needs GPU and you will probably need to download the weights for these models as they are too large to fit in github. This script produces the macro-AUROC for this one seed and if all seeds are used then it also needs to take the mean and you will get data that are stored in "ptbxl_latent32_vs_full37_10seed_summary.csv"

## Counterfactual example

The script "counterfactual_clbbb.py" can be run with GPU and creates the CLBBB counterfactual example in the paper and also an animation that shows all the steps and their reconstruction! 

## Results

<p align="center">
  <img src="plots/counterfactual_clbbb.gif"
       alt="CLBBB counterfactual ECG"
       width="750">
</p>
