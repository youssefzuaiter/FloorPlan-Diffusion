"""Project plan data shared by the figures and the report: activities, CPM schedule, Gantt, risks."""

from datetime import date, timedelta

START = date(2026, 10, 5)  # Monday of week 1
NOW_WEEK = 3  # 19-25 Oct 2026; the report is written on 22 Oct 2026
TOTAL_WEEKS = 15


def week_start(w: int) -> date:
    return START + timedelta(days=7 * (w - 1))


# id, name, short name, duration (weeks), predecessors, status ("done" | "doing" | "planned"), work package
ACTIVITIES = [
    ("A", "Project definition, requirements and work plan", "Definition & plan", 2, [], "done"),
    ("B", "Core implementation: data, model, sampler, topology, validator, ONNX, UI", "Core implementation", 1, [], "done"),
    ("C", "Training route set-up (Kaggle attempt, then Colab)", "Training route", 1, ["B"], "done"),
    ("D", "Model training, 50,000 steps on Colab", "Training (50k steps)", 3, ["C"], "doing"),
    ("E", "Literature search and report sections 1-4", "Report sections 1-4", 1, ["A"], "doing"),
    ("F", "Report sections 5-7: method, implementation, issues log", "Report sections 5-7", 2, ["E"], "planned"),
    ("G", "Evaluation: KID/FID, constraint adherence, guidance sweep, memorization check", "Evaluation", 2, ["D"], "planned"),
    ("H", "Final ONNX export, app update, integration tests", "Final export & app", 1, ["D"], "planned"),
    ("I", "Report sections 8-10: experiments, results, validation", "Report sections 8-10", 1, ["G", "F"], "planned"),
    ("J", "Robustness tests: noise, rare constraints, fewer sampling steps", "Robustness tests", 2, ["G"], "planned"),
    ("K", "Improvement iteration, e.g. validity-guided sampling", "Improvement iteration", 2, ["G"], "planned"),
    ("L", "Integration, final evaluation, report sections 11-12", "Integration & evaluation", 2, ["H", "I", "J", "K"], "planned"),
    ("M", "Final report: abstract, conclusion, appendices, proofreading", "Final report", 2, ["L"], "planned"),
    ("N", "Demonstration, presentation and submission", "Demo & submission", 1, ["M"], "planned"),
]
IDS = [a[0] for a in ACTIVITIES]
INFO = {a[0]: a for a in ACTIVITIES}


def cpm():
    """Forward/backward pass in whole weeks. ES/EF are week numbers (EF = last week worked)."""
    es, ef = {}, {}
    for aid, _, _, dur, preds, _ in ACTIVITIES:  # listed in a valid topological order
        es[aid] = max([ef[p] + 1 for p in preds], default=1)
        ef[aid] = es[aid] + dur - 1
    end = max(ef.values())
    succ = {i: [] for i in IDS}
    for aid, _, _, _, preds, _ in ACTIVITIES:
        for p in preds:
            succ[p].append(aid)
    lf, ls = {}, {}
    for aid in reversed(IDS):
        lf[aid] = min([ls[s] - 1 for s in succ[aid]], default=end)
        ls[aid] = lf[aid] - INFO[aid][3] + 1
    slack = {i: ls[i] - es[i] for i in IDS}
    critical = [i for i in IDS if slack[i] == 0]
    return dict(es=es, ef=ef, ls=ls, lf=lf, slack=slack, critical=critical, end=end, succ=succ)


CPM = cpm()

MILESTONES = [  # week, text
    (1, "M1 core code complete (8 Oct)"),
    (3, "M2 sections 1-4 due (23 Oct)"),
    (5, "M3 training complete"),
    (7, "M4 evaluation complete"),
    (11, "M5 integration complete"),
    (14, "M6 final report and demo"),
]

# id, risk, likelihood (1-5), impact (1-5), mitigation, status
RISKS = [
    ("R1", "Colab session ends or disconnects during the 35-hour training run", 4, 3,
     "Checkpoint every 1,000 steps to Google Drive; STOP file for a clean pause; --resume continues from the newest checkpoint",
     "Occurred on Kaggle (about 7,000 steps lost). On Colab, resume from step 2,000 and a clean stop at step 10,009 both worked"),
    ("R2", "Trained model follows the area and room-count constraints poorly", 3, 5,
     "Guidance-scale sweep, compare against unconditional and shuffled-constraint controls, fall back to stronger conditioning (more tokens, per-type counts)",
     "Open until the evaluation in weeks 6–7"),
    ("R3", "Memorization of the small training set (5,092 training floors)", 3, 4,
     "Dihedral augmentation, nearest-neighbor IoU check against the training set, compare EMA checkpoints",
     "Open; prolonged training is known to reduce diversity [Boundary-Constrained]"),
    ("R4", "Dataset bias (single market) and annotation noise", 4, 2,
     "State the limitation in the model card, skip oversized and empty floors, do not claim generalization",
     "Accepted; 81 floors skipped"),
    ("R5", "Validator rules raise false alarms or miss problems", 3, 3,
     "Calibrate every rule on real floors first, report the real-data pass rate as the ceiling, state that this is screening and not certification",
     "Mitigated: the 8 m² rule moved from per room to per plan after it flagged 98.2 % of real floors"),
    ("R6", "Compute quota or time shortfall (35 GPU hours on a free tier)", 3, 4,
     "One spare week in the plan, resumable runs, fall back to the EMA weights of an earlier checkpoint",
     "Open; 10,009 of 50,000 steps done on 22 Oct"),
    ("R7", "CC BY-NC-SA 4.0 license limits how the model can be used", 2, 3,
     "Academic, non-commercial use only; keep the share-alike notice on weights and processed data",
     "Accepted"),
    ("R8", "Single developer: illness, laptop failure or lost files", 2, 4,
     "Checkpoints and notebook live on Google Drive; copy the project folder to cloud storage every week",
     "Open"),
    ("R9", "ONNX or Core ML export does not run on the target laptop", 2, 3,
     "Parity test against PyTorch (measured 0.24 % of the output range), CPU fallback (about 218 s per plan)",
     "Mitigated: export verified with the untrained model"),
]

if __name__ == "__main__":
    for i in IDS:
        print(i, CPM["es"][i], CPM["ef"][i], CPM["ls"][i], CPM["lf"][i], "slack", CPM["slack"][i])
    print("end week", CPM["end"], "critical", CPM["critical"])
    for w in range(1, TOTAL_WEEKS + 1):
        print(w, week_start(w))
