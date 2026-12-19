"""Know when unsure: a species classifier for citizen tick photos vs. calibrated, ensembled and
triage versions, tested on a realistic stream (25% poor photos, 15% non-tick objects).
Writes results/results.json, results/risk_coverage.png, results/examples.png."""
import json, os, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from tickunsure.synth import dataset, photo, SPECIES
from tickunsure.train import train, logits, softmax, fit_temperature, ece, risk_coverage


def main():
    os.makedirs("results", exist_ok=True); t0 = time.time()
    X, y, q = dataset(2400, 1)                                   # clean, expert-verified tick photos
    Xv, yv, qv = dataset(500, 2)                                 # validation (clean)
    Xtr, ytr, qtr = dataset(3000, 3, p_poor=0.25, p_decoy=0.15)  # stream-like data with quality / not-a-tick labels
    Xs, ys, qs = dataset(1200, 4, p_poor=0.25, p_decoy=0.15)     # realistic test stream
    Xc, yc, qc = dataset(600, 5)                                 # clean test

    ens = [train(X, y, q, epochs=12, seed=s) for s in range(3)]
    tri = train(Xtr, ytr, qtr, triage=True, epochs=12, seed=0)
    print("trained", round(time.time() - t0), "s")

    zv = logits(ens[0], Xv)[0]; T = fit_temperature(zv, yv)

    def probs(kind, Xx):
        if kind == "baseline":
            return softmax(logits(ens[0], Xx)[0])
        if kind == "temperature scaled":
            return softmax(logits(ens[0], Xx)[0], T)
        if kind == "deep ensemble (3)":
            return np.mean([softmax(logits(m, Xx)[0]) for m in ens], 0)
        if kind == "triage model":
            return softmax(logits(tri, Xx)[0])

    kinds = ["baseline", "temperature scaled", "deep ensemble (3)", "triage model"]
    res = {"temperature": round(T, 2), "clean_test": {}, "poor_photos": {}, "stream": {}, "detection_AUROC": {}}
    tick_s = ys >= 0; poor_t = tick_s & (qs == 1)
    for k in kinds:
        pc = probs(k, Xc); ps = probs(k, Xs)
        res["clean_test"][k] = {"accuracy": round(float((pc.argmax(1) == yc).mean()), 3), "ECE": round(ece(pc, yc), 3)}
        pp, yp = ps[poor_t], ys[poor_t]
        res["poor_photos"][k] = {"accuracy": round(float((pp.argmax(1) == yp).mean()), 3),
                                 "mean_confidence": round(float(pp.max(1).mean()), 3), "ECE": round(ece(pp, yp), 3)}
        # stream: answer only if confidence >= tau, tau chosen so 95% of clean validation images are answered
        pv = probs(k, Xv); tau = float(np.quantile(pv.max(1), 0.05))
        conf = ps.max(1); pred = ps.argmax(1); correct = (pred == ys) & tick_s
        answered = conf >= tau
        if k == "triage model":
            _, pq, pt = logits(tri, Xs)
            answered &= (pt >= 0.5) & (pq < 0.5)
        res["stream"][k] = {"answered_share": round(float(answered.mean()), 3),
                            "accuracy_when_answered": round(float(correct[answered].mean()), 3),
                            "silent_errors_share_of_all_images": round(float((answered & ~correct).mean()), 3),
                            "wrong_species_given_to_non_ticks": round(float((answered & ~tick_s).sum() / max((~tick_s).sum(), 1)), 3)}
        aurc, sel80 = risk_coverage(conf, correct)
        res["stream"][k]["AURC"] = round(aurc, 3); res["stream"][k]["selective_accuracy_at_80pct"] = round(sel80, 3)
        res["detection_AUROC"][f"{k}: max-softmax flags non-tick"] = round(float(roc_auc_score(~tick_s, -conf)), 3)
        res["detection_AUROC"][f"{k}: max-softmax flags poor tick photo"] = round(float(roc_auc_score(qs[tick_s], -conf[tick_s])), 3)
    _, pq, pt = logits(tri, Xs)
    res["detection_AUROC"]["triage: not-a-tick head"] = round(float(roc_auc_score(~tick_s, -pt)), 3)
    res["detection_AUROC"]["triage: quality head flags poor tick photo"] = round(float(roc_auc_score(qs[tick_s], pq[tick_s])), 3)
    # triage routing summary
    route = np.where(pt < 0.5, "not a tick", np.where(pq >= 0.5, "ask for a new photo", "species or expert"))
    res["triage_routing"] = {r: {"share": round(float((route == r).mean()), 3),
                                 "true_non_ticks": int(((route == r) & ~tick_s).sum()),
                                 "true_poor_ticks": int(((route == r) & poor_t).sum()),
                                 "good_ticks": int(((route == r) & tick_s & (qs == 0)).sum())} for r in np.unique(route)}
    res["runtime_s"] = round(time.time() - t0)
    json.dump(res, open("results/results.json", "w"), indent=2)
    print(json.dumps(res, indent=1))

    fig, ax = plt.subplots(figsize=(6, 4))
    for k, c in zip(kinds, ["#c0392b", "#e67e22", "#2471a3", "#117a65"]):
        ps = probs(k, Xs); conf = ps.max(1); correct = (ps.argmax(1) == ys) & tick_s
        if k == "triage model":
            conf = conf * pt * (1 - pq)
        o = np.argsort(-conf); risk = 1 - np.cumsum(correct[o]) / np.arange(1, len(o) + 1)
        ax.plot(np.arange(1, len(o) + 1) / len(o), risk, c=c, label=k)
    ax.set_xlabel("coverage (share of photos answered automatically)"); ax.set_ylabel("error rate among answered")
    ax.set_title("risk–coverage on a realistic photo stream"); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig("results/risk_coverage.png", dpi=150)

    rng = np.random.default_rng(7); fig, axs = plt.subplots(2, 5, figsize=(9, 4))
    for j, lab in enumerate([0, 1, 2, 3, -1]):
        for r, qq in enumerate(["good", "poor"]):
            axs[r, j].imshow(photo(rng, lab, qq).transpose(1, 2, 0)); axs[r, j].axis("off")
        axs[0, j].set_title(SPECIES[lab] if lab >= 0 else "not a tick", fontsize=7)
    axs[1, 0].set_ylabel("poor photo"); fig.tight_layout(); fig.savefig("results/examples.png", dpi=110)


if __name__ == "__main__":
    main()
