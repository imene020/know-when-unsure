# know-when-unsure

**Species identification from citizen-science tick photos that knows when it should not answer.**

Citizen-science image streams are messy: people send blurry, dark or half-covered photos, and sometimes something that is not a tick at all (a seed, lint, a spider). A species classifier trained on clean, expert-verified images answers all of them, and answers confidently. This project measures how often that produces a **silent error** (a wrong species with no warning), and compares the standard fixes: temperature scaling, deep ensembles, and a triage model with image-quality and not-a-tick heads.

## Data (synthetic, with known ground truth)
`tickunsure/synth.py` renders 64×64 "phone photos" of four classes with simplified, illustrative morphology: *Ixodes ricinus* (small, plain dark scutum, long mouthparts), *Dermacentor reticulatus* (ornate, marbled scutum), *Hyalomma marginatum* (large, banded legs) and engorged *Ixodes* (swollen grey body). Photos vary in background (skin, fabric, paper, grass), scale, rotation, lighting and JPEG compression. **Poor photos** add strong blur, low light, noise and partial occlusion. **Decoys** are seeds, lint, crumbs and spiders (8 legs, but no scutum or mouthparts). The class mix is imbalanced (55% *I. ricinus*), as in real submissions.

## Methods
- **Baseline:** CNN (PyTorch) trained on 2,400 clean tick photos.
- **Temperature scaling** fitted on a clean validation set.
- **Deep ensemble** of 3 CNNs (different seeds).
- **Triage model:** same CNN with three heads (species, image quality, tick vs not-a-tick), trained on 3,000 stream-like photos where experts marked poor photos and non-ticks. The species loss is used only on usable photos.
- **Test stream:** 1,200 photos with 25% poor photos and 15% non-ticks. Every method answers only when its confidence is above a threshold set so that 95% of clean validation photos are answered. The triage model also routes photos to *"not a tick"* or *"please send a new photo"*.

## Results

| method | answered | accuracy when answered | **silent errors** (share of all photos) | species given to non-ticks |
|---|---|---|---|---|
| baseline | 73% | 0.85 | **11.2%** | 24% |
| temperature scaled | 74% | 0.84 | 11.7% | 27% |
| deep ensemble (3) | 69% | 0.90 | 6.9% | 16% |
| **triage model** | 59% | **0.99** | **0.7%** | **4%** |

**On poor photos**, the baseline is right only 38% of the time but **92% confident on average** (ECE 0.54). Temperature scaling fitted on clean data makes it *worse* (T = 0.3 sharpens the probabilities, ECE 0.61), because the clean validation set is almost perfectly separable. The ensemble lowers overconfidence (ECE 0.34) but does not remove it.

**Detection (AUROC):** max-softmax confidence detects non-ticks at 0.83 and poor photos at only 0.63. The triage heads detect them at **0.99** and **1.00**. The triage router sent 256 of 267 poor tick photos to "please send a new photo" and 154 of 189 non-ticks to "not a tick", without diverting a single good tick photo.

![risk–coverage](results/risk_coverage.png)

**What the results show**
1. Clean-test accuracy (100% here) does not predict performance on a citizen-science stream. One photo in nine gets a confident wrong answer.
2. Calibrating on clean validation data can make things worse under shift. Calibration has to be measured on the data the model will actually see.
3. Ensembles help, but the biggest gain comes from making the "I can't tell" cases explicit: **image-quality and not-a-tick labels, which experts already give, are worth more than a better species head.**
4. The design for a real system: route poor photos back to the citizen with a request for a better photo, reject non-ticks, answer confident usable photos, and send the remaining uncertain ones to an expert.

## Limitations / next steps
- Synthetic morphology. Real species differ in subtler features (festoons, scutum shape, palps), life stages and sexes, so the next step is the same protocol on real Report Tick photos with expert labels.
- Add a detection stage (crop the tick before classifying), conformal prediction sets with coverage guarantees, and label-noise handling for crowd labels.

## Reproducing the results

```bash
pip install -e . pytest
pytest -q
python run_all.py
```

`run_all.py` takes about 6 minutes on a CPU and writes the tables and figure to `results/`.
