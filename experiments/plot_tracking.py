"""Reproduce the two-bubble comparison and the independent crowded benchmark.

From repository root, run PYTHONPATH=src python experiments/plot_tracking.py
after the 24-job aggregate is available. The optional --crossing-only flag
skips the crowded benchmark. No WP8 test case or training code is accessed.
"""
import argparse
import hashlib
from collections import Counter
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results")
NAVY, TEAL, RED, BLUE, GREY = "#16334a", "#007769", "#c54a2b", "#3968ac", "#5a7282"
plt.rcParams.update({
    "font.size": 10, "axes.labelcolor": NAVY, "text.color": NAVY,
    "xtick.color": GREY, "ytick.color": GREY, "axes.edgecolor": "#a9b9c3",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlesize": 11,
    "legend.frameon": False, "axes.axisbelow": True, "grid.color": "#e0e9ed",
    "legend.fontsize": 9, "savefig.dpi": 180, "pdf.fonttype": 42,
})


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), bbox_inches="tight", pad_inches=.12)
    plt.close(fig)

from sbulm.baselines import hungarian_tracker
from sbulm.calibration import physical_crossing_config
from sbulm.data import DetectionSequence
from sbulm.localization import MaternLocalizationModel, enumerate_matern_localization_posterior
from sbulm.simulation import simulate_crossing
from sbulm.smc import AnnealedSMCConfig, sample_matern_localization_posterior
from sbulm.tsbm_reference import (
    collapse_global_label_probabilities, enumerate_tsbm_brownian_localization_posterior,
)
from sbulm.wp2_likelihood import REFERENCE_COORDINATE_STD, REFERENCE_LENGTH_SCALE


def crossing():
    # Reuse the archived bridge experiment's observations. The two targets
    # differ in their priors and endpoint treatment, so match each separately.
    archive = json.loads((OUT/"tsbm_wp2_calibration.json").read_text())
    label = archive["best_canonical_tv_checkpoint_by_regime"]["ambiguous"]
    run = next(r for r in archive["runs"] if r["label"]==label)
    params = run["regime_parameters"]
    cfg = physical_crossing_config(central_separation_um=params["separation_um"],
                                   localization_std_um=params["localization_std_um"])
    _, seq = simulate_crossing(cfg, seed=params["simulation_seed"])
    norm_seq = DetectionSequence(times=np.linspace(0, 1, seq.n_frames),
                                 detections=seq.detections, reference_ids=seq.reference_ids)
    brown = enumerate_tsbm_brownian_localization_posterior(
        norm_seq, localization_std=cfg.localization_std,
        diffusion_std=run["physical_design"]["brownian_diffusion_std_mm_per_sqrt_normalized_time"])
    _, pb = collapse_global_label_probabilities(brown.associations,brown.probabilities)
    rb = run["canonical_rao_blackwellized_target"]
    np.testing.assert_allclose(pb.max(), rb["exact_map_mass"], atol=1e-10)
    kwargs = dict(localization_std=cfg.localization_std, coordinate_std=REFERENCE_COORDINATE_STD,
                  length_scale=REFERENCE_LENGTH_SCALE)
    exact = enumerate_matern_localization_posterior(seq, **kwargs)
    m = MaternLocalizationModel(seq, **kwargs)
    p = exact.probabilities
    assert len(p)==len(pb)==256
    paths = [tuple(a[:,0]) for a in exact.associations]
    ha, _ = hungarian_tracker(seq)
    h = paths.index(tuple(ha[:,0]))
    order = np.argsort(-p)
    means, _ = m.conditional_path_moments(exact.associations[order[:2]])
    trials = []
    for n in (256, 1024, 4096, 8192):
        for seed in range(31,39):
            res = sample_matern_localization_posterior(
                seq, **kwargs, config=AnnealedSMCConfig(n_particles=n,seed=seed))
            counts = Counter(tuple(a[:,0]) for a in res.associations)
            q = np.array([counts[a] for a in paths])/n
            np.testing.assert_allclose(q.sum(),1)
            tv = float(.5*abs(q-p).sum())
            trials.append(dict(n=n,seed=seed,tv=tv,mode1=float(q[order[0]]),
                               mode2=float(q[order[1]])))
            if n==8192 and seed==31:
                display = q
    best = [next(r for r in archive["runs"] if r["label"]==key)
            for key in archive["best_canonical_tv_checkpoint_by_regime"].values()]
    summary = dict(physical_scene=params, hungarian_mass=float(p[h]),
                   hungarian_rank=int(np.where(order==h)[0][0]+1),
                   modes=[dict(association=list(map(int,paths[k])), exact=float(p[k]),
                               smc=float(display[k])) for k in order],
                   smc_trials=trials, tsbm_archived=[{
                       k:r[k] for k in ["label","regime","canonical_total_variation",
                          "canonical_tv_finite_sample_q95","endpoint_joint_total_variation",
                          "canonical_rao_blackwellized_target","hard_projection_credible_set_recall_95",
                          "hard_projection_exact_mass_covered","canonical_sliced_wasserstein_um"]}
                       for r in best])
    (OUT/"tracking_modes.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(h,p[h],summary["hungarian_rank"],p[order[:6]],display[order[:6]])
    print([(n,np.median([r["tv"] for r in trials if r["n"]==n]))
           for n in (256,1024,4096,8192)])
    print([x for x in trials if x["n"]==8192][0])
    plot_modes(seq, ha, means, p[order], display[order], trials, best, exact.associations[order[:2]])


def plot_modes(seq, ha, means, p, q, trials, best, modes):
    fig,axes = plt.subplots(2,3,figsize=(11.8,6.65),layout="constrained")
    pts = np.stack(seq.detections)*1000
    frames = np.arange(1,len(pts)+1)
    assigned = pts[np.arange(len(pts))[:,None],ha]
    for j,(ax,track) in enumerate(zip(axes[0],[assigned,*list(means*1000)])):
        title = "A    Hungarian assignment" if j==0 else (
            f"{'BC'[j-1]}    Mode {j}   ·   {100*p[j-1]:.1f}%")
        ax.set_title(title,pad=9)
        ids = ha if not j else modes[j-1]
        ax.axvspan(4.65,5.35,color="#efe7d5",zorder=-1)
        for k,c in enumerate([TEAL,RED]):
            ax.plot(frames,track[:,k,0],lw=2,color=c)
            ax.scatter(frames,pts[np.arange(len(pts)),ids[:,k],0],s=32,c=c,
                       edgecolors="white",lw=.8,zorder=3)
        ax.set(xticks=[1,3,5,7,9], xlabel="Frame",ylim=(-38,38))
        if j==0:
            ax.set_ylabel("Lateral position (µm)")
        ax.grid(axis="y")
    ax=axes[1,0]
    x=np.arange(5)
    for off,v,c,t in [(-.18,p,NAVY,"Exact"),(.18,q,TEAL,"SMC")]:
        ax.bar(x+off,np.r_[v[:4], v[4:].sum()],width=.36,color=c,label=t)
    ax.set_xticks(x,["1","2","3","4","Rest"])
    ax.set(ylabel="Probability",xlabel="Rank under exact posterior")
    ax.set_title("D    Matérn target",pad=9)
    ax.legend()
    ax.grid(axis="y")
    ax=axes[1,1]
    ns = [256,1024,4096,8192]
    values = np.array([[r["tv"] for r in trials if r["n"]==n] for n in ns])
    ax.plot(range(4),np.median(values,axis=1),marker="o",color=TEAL,label="Median")
    for j,y in enumerate(values):
        ax.scatter(j+np.linspace(-.11,.11,len(y)),y,c=GREY,alpha=.7,s=15)
    ax.set_xticks(range(4),ns)
    ax.set(ylabel="Total variation",xlabel="Particles",ylim=(0,values.max()*1.1))
    ax.set_title("E    SMC   ·   eight seeds",pad=9)
    ax.grid(axis="y")
    ax.legend()
    ax=axes[1,2]
    for off,field,color,label in [(-.18,"canonical_total_variation",RED,"TSBM"),
                                 (.18,"canonical_tv_finite_sample_q95",GREY,"Exact draws, 95th pct.")]:
        v=[r[field] for r in best]
        bars=ax.bar(np.arange(2)+off,v,width=.36,color=color,label=label)
        ax.bar_label(bars,fmt="%.3f",fontsize=9,padding=2)
    ax.set_xticks([0,1],[r["regime"].capitalize() for r in best])
    ax.set(ylabel="Total variation",xlabel="Archived bridge experiments",ylim=(0,1.35))
    ax.set_title("F    Brownian target",pad=9)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y")
    save(fig,"tracking_modes")


def crowded():
    """Verify every plotted TV from original 3D probabilities and pinned references."""
    aggregate = json.loads((OUT/"wp11aq_bound_cohort_comparison.json").read_text())
    bindings = aggregate["protocol"]["bindings"]
    if len(aggregate["cases"]) != 3 or len(aggregate["protocol"]["schedule"]) != 24:
        raise ValueError("Incomplete comparison")
    fig,axes = plt.subplots(2,3,figsize=(11.5,6.1),layout="constrained")
    names = ["crowded_18","crowded_19_first","crowded_19_second"]
    titles = ["A    18 detections","B    19 detections, scene 1","C    19 detections, scene 2"]
    max_tv = 0.
    max_p = 0.
    for j,key in enumerate(names):
        case = aggregate["cases"][key]
        raw = (OUT/"wp11ap_references"/f"{case['index']}.json").read_bytes()
        if hashlib.sha256(raw).hexdigest()!=bindings[key]["reference_sha256"]:
            raise ValueError("Wrong numerical reference")
        target = np.array(json.loads(raw)["checks"]["1.0"]["paired"]["joint"])
        np.testing.assert_allclose(target.sum(),1.,atol=1e-12,rtol=0.)
        x = np.arange(len(target))
        ax=axes[1,j]
        exact=target.sum(axis=(1,2))
        ax.fill_between(x,0,exact,color="#cad9e4",alpha=.7)
        ax.plot(x,exact,color=NAVY,lw=2,label="Reference")
        pairs = []
        seeds=bindings[key]["seeds"]
        for arm,c,label in (("control",RED,"Control"),("candidate",TEAL,"Whole slot")):
            tv, marginals = [],[]
            for seed in seeds:
                entry=case["runs"][str(seed)][arm]
                saved=(OUT/"wp11aq_bound_cohort_runs"/f"{key}_{arm}_{seed}.json").read_bytes()
                if hashlib.sha256(saved).hexdigest()!=entry["run_sha256"]:
                    raise ValueError("Checkpoint changed")
                record=json.loads(saved)
                q=np.array(record["joint_alive_by_sixth_by_last_clutter"])
                assert q.shape==target.shape and q.min()>=0 and q.sum()==1
                tv.append(float(.5*np.abs(q-target).sum()))
                np.testing.assert_allclose(tv[-1],entry["errors"]["full_joint_tv"],atol=1e-12,rtol=0.)
                marginals.append(q.sum(axis=(1,2)))
            pairs.append(tv)
            max_tv=max(max_tv,max(tv))
            marginal=np.mean(marginals,axis=0)
            max_p=max(max_p,max(marginal),max(exact))
            ax.plot(x,marginal,color=c,lw=1.8,ls="--" if arm=="control" else "-",
                    label=label,marker="o" if arm=="candidate" else None,ms=3)
            np.testing.assert_allclose(np.median(tv),case["comparison"][arm+"_medians"]["full_joint_tv"])
        ax.set(xlim=(9,32),xticks=[10,15,20,25,30],xlabel="Total active bubble-frames")
        ax.grid(axis="y")
        if j==0:
            ax.set_ylabel("Marginal probability")
            ax.legend(loc="upper left",fontsize=8)
        ax=axes[0,j]
        for k,(a,b) in enumerate(zip(*pairs)):
            ax.plot([k,k],[a,b],lw=1.8,color="#9baebb")
        ax.axhline(.12,ls=":",color=GREY,lw=1.5)
        for vals,c,marker in zip(pairs,[RED,TEAL],["s","o"]):
            ax.scatter(range(4),vals,color=c,marker=marker,s=52,zorder=3)
        ax.set_title(titles[j],pad=9)
        ax.set_xticks(range(4),seeds)
        ax.set(xlabel="Paired seed",xlim=(-.5,3.5))
        if j==0:
            ax.set_ylabel("Full-joint TV")
        ax.grid(axis="y")
    for ax in axes[0]:
        ax.set_ylim(0, max_tv*1.12)
    for ax in axes[1]:
        ax.set_ylim(0, max_p*1.15)
    save(fig,"wp11aq_comparison")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--crossing-only", action="store_true")
    mode.add_argument("--crowded-only", action="store_true")
    args=parser.parse_args()
    if not args.crowded_only:
        crossing()
    if not args.crossing_only:
        crowded()
