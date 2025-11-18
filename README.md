# HMM‑GMM Phonetic Decoding Lab 

This repository is a small HTK‑based pipeline for phonetic HMM training and evaluation with:
- MFCC extraction (HCopy),
- HCompV initialization,
- per‑phone HInit / HRest,
- HERest EM re‑estimation,
- optional GMM expansion (HHEd MU steps),
- decoding (HVite) and scoring (HResults),
- simple noise augmentation and plotting utilities.

This README summarises what was done, how to reproduce experiments, and key notes / diagnostics.

Contents
- scripts:
  - `do_all.py` — main script: feature extraction, training, GMM expansion, testing, plotting.
- data:
  - `data/*.wav` — audio
  - `data/Thomas_lemonde_1_150_aligned.mlf` — phonetic alignments (MLF)
  - `data/phonelist` — phone list
  - `data/train.scp`, `data/test.scp` — generated feature file lists
- models/: HMMs and intermediate dirs created during training
- plots/: generated diagnostic plots (likelihood evolution, SNR→accuracy, etc.)
- htk/: HTK config and scripts (`mfcc.cnf`, `lvf.hed`, ...)

What I implemented and ran (summary)
- Feature extraction:
  - MFCCs produced by HCopy according to `htk/config/mfcc.cnf`.
- Initialization:
  - Global stats and variance floors computed with HCompV.
  - Single‑phone model initialisation using HInit, refined by HRest.
- EM training:
  - HERest run for `nIte` iterations to obtain monophone models.
- GMM expansion (optional `step_hmm_gmm=1`):
  - Create working GMM MMF from the 1‑mixture baseline.
  - Apply mixture increases with HHEd (MU 2, MU 4, MU 6 as configured) and run HERest after each MU to reestimate parameters.
  - Saved a canonical `models/final_model.mmf` for decoding.
- Evaluation:
  - HVite + HResults for phone decoding; optional HVite `-o` flags used to output state sequences for analysis.
- Noise experiments:
  - `add_noise()` mixes babble noise at chosen SNRs; benchmarked accuracy vs SNR.
  - Generated plots for SNR vs accuracy and mixture count vs accuracy gain (examples included).

How to reproduce (quick)
1. Install requirements
   - HTK (binaries under `htk/bin/linux` expected)
   - Python packages: numpy, scipy, librosa, soundfile, matplotlib, pandas, scikit‑learn
   - On Debian/Ubuntu: `sudo apt install python3-numpy python3-scipy python3-matplotlib python3-pip libsndfile1` then `pip3 install librosa soundfile pandas scikit-learn`

2. Configure variables inside `do_all.py` (top of file):
   - `htk_bin_dir`, `audio_dir`, `corpus_mlf`, `phonelist`, `hmm_proto`
   - `target_snr`, `nIte`, `step_*` flags
   - `final_model_filename` default is `models/final_model.mmf`

3. Run the pipeline
   - From project root:
     - Extract features & train & test:
       - `python3 do_all.py`
     - Use flags in the file to enable/disable steps (noise, GMM, plotting).

Notes on the GMM vs single‑Gaussian experiments
- Baseline: train 1‑mixture HMMs and evaluate.
- GMM expansion: copy baseline MMF to `monophone_gmm.mmf`, apply MU steps with HHEd and reestimate with HERest.
- Important: keep the number of HERest iterations comparable between baseline and GMM experiments to avoid biased comparisons (GMM often gets extra iterations in naive scripts).
- The implemented flow in this repo supports staged MU increases (2 → 4 → 6). Check `do_all.py` where MU and HERest loops are implemented.

How to get full state sequence for one sentence
- Use HVite option `-o ST` (or `-o STM` to include model names) to write state‑level segmentation into the recognition MLF.
  Example (in `do_test()` replace existing HVite command or run manually):
  ```
  htk/bin/linux/HVite -A -y rec -o ST -p -20 -a -m -T 1 -S data/test.scp -H models/final_model.mmf -i data/rec.mlf -w lm/wnet lm/dict_phones data/phonelist
  ```
- The produced `data/rec.mlf` will contain lines like:
  ```
  <start> <end> phone[stateIdx] <score>
  ```
  Times are HTK units (100 ns). Convert to seconds: value / 1e7.

State occupancy pattern (observed & expected)
- For canonical left‑to‑right 3‑emitting‑state phone HMMs (states 2–4 in proto):
  - Middle state (state 3) typically has the largest occupancy for vowels (steady nucleus).
  - Initial and final emitting states are shorter (onset/offset transitional frames).
- Explanation:
  - Vowels have a relatively stationary spectral center (nucleus) → high self‑loop probability in middle state → longer occupancy in Viterbi path.
  - Coarticulation causes shorter transitions at edges; training increases self‑loop for the central state because more frames fall there.

Diagnostics and plotting
- Likelihood evolution: `do_all.py` captures HRest / HERest outputs and plots per‑phone and per‑iteration likelihoods (saved under `plots/`).
- SNR experiments:
  - Use `target_snr` and `add_noise()` to generate noisy signals.
  - Typical SNR sweep: [30, 20, 15, 10, 5, 0, -5] dB.
  - Plot SNR vs accuracy to quantify robustness.
- Check mixture counts:
  - `grep -n "<NUMMIXES>" models/final_model.mmf | head`

Common issues & troubleshooting
- Permission denied calling HTK binaries:
  - Ensure executables have +x: `chmod +x htk/bin/linux/*`
  - Check `mount | grep noexec` if running from a noexec mount.
- HHEd / HCopy / HERest failing:
  - Inspect `models/htk_train.log` or the stdout captured in `run_cmd_capture`.
  - Ensure file paths are correct and MMF files exist before applying HHEd MU edits.
- If GMM splitting appears ineffective:
  - Confirm `monophone_gmm.mmf` exists and `<NUMMIXES>` lines updated.
  - After HERest, repack the per‑HMM outputs back into the MMF (HHEd -d … -w … with `lvf.hed`).

What to report in the lab writeup
- Training protocol: data split, features, proto topology, number of EM iterations.
- Comparisons:
  - Single Gaussian vs GMM: report absolute gains (Acc_GMM − Acc_1G) and/or relative error reduction.
  - SNR sweep: show SNR vs accuracy plot and discuss robustness.
  - Mixture sweep: show #components vs gain plot (interpret optimal number and overfitting).
- State occupancy example: include one sentence MLF excerpt and table with per‑phone per‑state durations (seconds) — explain pattern for vowels.
- Short discussion: why GMM helps under noisy training (captures multi‑modal/noise variance), why gain saturates, and pitfalls (overfitting, insufficient data per mixture).

Useful snippets
- Parse `rec.mlf` to compute per‑phone per‑state occupancy (quick Python example inside repo if needed).
- Extract likelihood scalars from HERest/HRest logs: `parse_herest_stats()` is included in `do_all.py`.

Final remarks
- The code is functional but keep an eye on:
  - consistent use of `-M` and `-w` options for HHEd/HERest so updated MMFs are written to expected locations,
  - parity in number of HERest iterations when comparing models,
  - adequate data per mixture when raising numbers of components.
