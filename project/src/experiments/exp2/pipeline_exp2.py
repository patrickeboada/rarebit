#!/usr/bin/env python3
"""Experiment 2: trainings, readouts and gates on <LAB_SERVER>.
The pipeline reads no score itself; score_exp2.py scores once, at the end.

    pipeline_exp2.py all    # every step below, in order; stops at the first failed gate; safe to relaunch

Steps (a step already passed with the same staged code and scripts is skipped):
    verify        staged code equals code_manifest.sha256 and the scripts equal SCRIPTS.sha256 (also before scoring)
    check_scorer  gate E-e (score_exp2.py check_scorer); redone when score_exp2.py or kitlib.py changed
    copy_extra    copy the two 0.1% titration sets, added later, from Experiment 1's data/ (gate E-b checks)
    tests         gate E-a, CPU part: the package test suite, CUDA hidden
    smoke         gate E-a, GPU part: gpu_smoke_exp2.py on toy data, in a fresh folder per attempt
    cvae          gate E-c: `nbcvae train` on the 12 copied Experiment 1 sets
    featcheck     gate E-g: featcheck_exp2.py (every CVAE fit G1 will read, then the stored-latent check)
    timing        gate E-f: fold_00 of four sets for B0, A2 and G1 at root A; projection against the cap
    run           B0, A2 (deeper MLP) and G1 (CVAE features) at roots A, B, C on 25 sets; readouts; gate E-d; one
                  scoring; member-level scores; logs/EXP2_DONE

Launch conditions: every step starts only when no Experiment 1 process runs
(a process whose command line names, or whose working folder is in, <DATA_ROOT>/rarebit_exp1_20261124),
no stray Experiment 2 job runs, the 1-minute load is under 20 and both GPUs have 24 GB free. Inside a step, every job
start waits while an Experiment 1 process runs. The cap of 55 GPU job-hours counts CVAE runs, timing jobs and member
trainings, finished and running; when it is reached, running GPU jobs are stopped, nothing is scored, and the
pipeline stops. Each training and readout is tried at most twice. One instance at a time (lock file). Stop it with
`kill -TERM <pid>`: it then stops its running jobs and writes logs/STOPPED.
"""
import csv
import fcntl
import gzip
import hashlib
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EXP2 = Path("<DATA_ROOT>/rarebit_exp2_20261124")
EXP1_DIR = "<DATA_ROOT>/rarebit_exp1_20261124"
CODE = EXP2 / "code" / "nbcvae"
DATA, RUNS, OUT, LOGS, RES, SCRIPTS = (EXP2 / d for d in ("data", "runs", "out", "logs", "results", "scripts"))
PY = "<DATA_ROOT>/nbcvae_model_tests_20261119/env/bin/python"
MT_OUT = Path("<DATA_ROOT>/nbcvae_model_tests_20261119/out")  # model tests' stored outputs, read only
MT_WALL = Path("<LAB_STAGING>/20261119_nbcvae_model_tests/logs/"
               "walltime.csv")
AD = Path("<LAB_STAGING>/20261115_nbcvae_algo_dev")
CPUS, LANES_PER_GPU, READOUT_LANES = "0-127", 4, 4
CAP_HOURS = 55.0
LOAD_LIMIT = 20.0
GPU_FREE_GB = 24.0  # of 48 GB per GPU
ATTEMPTS = 2  # each training and readout is tried at most twice
WAIT_LOG_SECONDS = 1800
CAP_POLL_SECONDS = 15  # the cap monitor's interval
sys.path.insert(0, str(AD / "scripts"))
sys.path.insert(0, str(SCRIPTS))
import sets as devsets  # noqa: E402  (contract and stored run of each development set)

ROOTS = {"A": (2718, 16180, 31415, 27182, 14142), "B": (10007, 20011, 30011, 40009, 50021),
         "C": (60013, 70001, 80021, 90001, 100003)}
ARMS = ["B0", "A2", "G1"]  # B0 the default; A2 = variant D; G1 = variant G
MLP = ["e7", "e8", "gate", "e8gate"]
G2_DEV = [f"g2_{g}_noise{n}_s{s}" for n in ("00", "20") for g in ("nb", "lnzi") for s in ("11", "12")]
DEV = ["ifnb_clean", "ifnb_uni20", "ifnb_nbr20", "lake_epi_devA", "lake_epi_devB"] + G2_DEV
TITR = [f"g2_nb_noise00_s{s}_c3000__Common_A__p{p}" for s in (41, 42) for p in ("2.5", "1.0", "0.5", "0.25")]
TITR_EXTRA = [f"g2_nb_noise00_s{s}_c3000__Common_A__p0.1" for s in (41, 42)]  # added later, reported only
CITE = ["citeseq_clean", "citeseq_noise20"]
EXP1 = TITR + TITR_EXTRA + CITE
SETS = DEV + EXP1
OUTER_FOLDS = {**{s: 4 for s in TITR + TITR_EXTRA}, **{s: 8 for s in CITE}}  # Experiment 1's settings
# B0 seconds per set and root, used only to order jobs (longest first): earlier development runs' walltimes for the
# development sets; rough guesses for the Experiment 1 sets. The arm factors likewise only order jobs.
ORDER_B0 = {"lake_epi_devA": 3706, "lake_epi_devB": 2096, "ifnb_clean": 325, "ifnb_uni20": 208, "ifnb_nbr20": 221,
            **{s: 85 for s in G2_DEV}, **{s: 400 for s in TITR + TITR_EXTRA}, **{s: 1000 for s in CITE}}
ORDER_ARM = {"B0": 1.0, "A2": 1.43, "G1": 1.3}
TIMING_SETS = ["ifnb_clean", "lake_epi_devA", "citeseq_clean", "g2_nb_noise00_s41_c3000__Common_A__p1.0"]
GPU_STEPS = ("cvae", "timing", "train")  # walltime steps counted against the cap
LOCK = threading.Lock()
RUNNING = {}  # pid -> dict(proc, kind, start)
STOP = threading.Event()  # set by SIGTERM or by the cap: no new job starts
CAP_HIT = threading.Event()


# ----------------------------------------------------------------------------------------------------- helpers
def say(msg):
    line = f"[{time.strftime('%F %T')}] {msg}"
    with LOCK:
        with open(LOGS / "pipeline.log", "a") as f:
            f.write(line + "\n")
    print(line, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def spec(s):
    if s in EXP1:
        return dict(contract=str(DATA / s / "dataset_contract.json"), run=str(RUNS / s))
    sp = devsets.spec(s)
    return dict(contract=sp["contract"], run=sp["run"])


def members_dir(s, arm, root):
    return OUT / s / "members" / arm / f"root_{root}"


def lib_dir(s, arm, root):
    return OUT / s / "lib" / arm / f"root_{root}"


def env(threads, gpu=None):
    e = dict(os.environ, PYTHONPATH=str(CODE / "src"), OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
             OPENBLAS_NUM_THREADS=str(threads), NUMEXPR_NUM_THREADS=str(threads), NBCVAE_TORCH_THREADS=str(threads))
    e["CUDA_VISIBLE_DEVICES"] = "" if gpu is None else str(gpu)
    return e


def run(cmd, log, threads, gpu=None, kind="cpu", cwd=None):
    """Run one command (under taskset), registered in RUNNING so the cap and SIGTERM can stop it."""
    with open(log, "a") as f:
        f.write(f"\n# {time.strftime('%F %T')} {' '.join(map(str, cmd))}\n")
        f.flush()
        p = subprocess.Popen(["taskset", "-c", CPUS] + [str(c) for c in cmd], stdout=f, stderr=f,
                             env=env(threads, gpu), cwd=cwd)
        with LOCK:
            RUNNING[p.pid] = dict(proc=p, kind=kind, start=time.time())
        try:
            return p.wait()
        finally:
            with LOCK:
                RUNNING.pop(p.pid, None)


def stamp(s, arm, root, step, where, seconds, rc):
    with LOCK:
        with open(LOGS / "walltime.csv", "a") as f:
            csv.writer(f).writerow([s, arm, root, step, where, round(seconds, 1), rc])


def job_hours():
    """GPU job-hours: finished CVAE runs, timing jobs and member trainings, plus the running ones so far."""
    total = 0.0
    with LOCK:
        if (LOGS / "walltime.csv").exists():
            total = sum(float(r[5]) for r in csv.reader(open(LOGS / "walltime.csv")) if r[3] in GPU_STEPS)
        now = time.time()
        total += sum(now - r["start"] for r in RUNNING.values() if r["kind"] in GPU_STEPS)
    return total / 3600


def terminate(kinds=None):
    with LOCK:
        procs = [r["proc"] for r in RUNNING.values() if kinds is None or r["kind"] in kinds]
    for p in procs:
        p.terminate()
    deadline = time.time() + 60
    for p in procs:
        try:
            p.wait(timeout=max(1, deadline - time.time()))
        except subprocess.TimeoutExpired:
            p.kill()


def stop(reason):
    STOP.set()
    terminate()
    (LOGS / "STOPPED").write_text(f"{time.strftime('%F %T')} {reason}\n")
    say(f"STOPPED: {reason}")
    sys.exit(1)


def on_term(signum, frame):
    STOP.set()
    say(f"signal {signum}: stopping running jobs")
    terminate()
    (LOGS / "STOPPED").write_text(f"{time.strftime('%F %T')} stopped by signal {signum}\n")
    say("STOPPED by signal")
    os._exit(1)


def scan():
    """(Experiment 1 processes, stray Experiment 2 jobs) as lists of (pid, command)."""
    me = os.getpid()
    with LOCK:
        ours = set(RUNNING)
    exp1, stray = [], []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit() or int(p.name) in ours or int(p.name) == me:
            continue
        try:
            cmd = (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
        except OSError:
            continue
        try:
            cwd = os.readlink(p / "cwd")
        except OSError:
            cwd = ""
        if EXP1_DIR in cmd or cwd == EXP1_DIR or cwd.startswith(EXP1_DIR + "/"):
            exp1.append((int(p.name), cmd[:140]))
        elif "nbcvae" in cmd and str(EXP2) in cmd and ("members" in cmd or "train" in cmd or "library" in cmd):
            stray.append((int(p.name), cmd[:140]))
    return exp1, stray


def gpu_free_gb():
    """Free memory (GB) of the two GPUs by torch.cuda.mem_get_info (nvidia-smi was not usable); [] on failure."""
    code = "import torch; print(' '.join(str(torch.cuda.mem_get_info(i)[0] / 1e9) for i in range(2)))"
    try:
        out = subprocess.run([PY, "-c", code], capture_output=True, text=True, timeout=180,
                             env=dict(os.environ, CUDA_VISIBLE_DEVICES="0,1"))
        return [float(x) for x in out.stdout.split()]
    except (subprocess.TimeoutExpired, ValueError, OSError):
        return []


def wait_free():
    """Wait until no Experiment 1 process or stray Experiment 2 job runs, load < LOAD_LIMIT, both GPUs free."""
    first, last_log = True, 0.0
    while True:
        exp1, stray = scan()
        load = os.getloadavg()[0]
        gpus = gpu_free_gb() if not exp1 and not stray and load < LOAD_LIMIT else []
        if not exp1 and not stray and load < LOAD_LIMIT and len(gpus) == 2 and min(gpus) >= GPU_FREE_GB:
            if not first:
                say(f"machine free: load {load:.1f}, GPU free GB {[round(g, 1) for g in gpus]}")
            return
        if time.time() - last_log >= WAIT_LOG_SECONDS:
            say(f"waiting: {len(exp1)} Experiment 1 processes {exp1[:3]}, {len(stray)} stray Experiment 2 jobs "
                f"{stray[:3]}, load {load:.1f}, GPU free GB {[round(g, 1) for g in gpus]}")
            last_log = time.time()
        first = False
        time.sleep(120)


def wait_exp1():
    """Inside a step: hold a job start while any Experiment 1 process runs."""
    held, last_log = False, 0.0
    while not STOP.is_set():
        exp1, _ = scan()
        if not exp1:
            if held:
                say("Experiment 1 process gone; job starts resume")
            return
        if time.time() - last_log >= WAIT_LOG_SECONDS:
            say(f"job starts held: {len(exp1)} Experiment 1 processes {exp1[:3]}")
            last_log = time.time()
        held = True
        time.sleep(60)


def cap_monitor(done):
    while not done.is_set():
        if job_hours() >= CAP_HOURS:
            CAP_HIT.set()
            STOP.set()
            say(f"CAP of {CAP_HOURS} GPU job-hours reached ({job_hours():.2f}); stopping running GPU jobs")
            terminate(GPU_STEPS)
            return
        done.wait(CAP_POLL_SECONDS)


def lanes(jobs, work):
    """work(job, gpu) for each job on LANES_PER_GPU lanes per GPU, in order; returns the failures."""
    q, failures = queue.Queue(), []
    for j in jobs:
        q.put(j)
    done = threading.Event()
    monitor = threading.Thread(target=cap_monitor, args=(done,), daemon=True)
    monitor.start()

    def lane(gpu):
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            wait_exp1()
            if not STOP.is_set() and job_hours() >= CAP_HOURS:
                CAP_HIT.set()
                STOP.set()
                say(f"CAP of {CAP_HOURS} GPU job-hours reached ({job_hours():.2f}); no new job starts")
            if STOP.is_set():
                failures.append(("cap" if CAP_HIT.is_set() else "stopped",) + tuple(j))
                continue
            try:
                if work(j, gpu):
                    failures.append(("job",) + tuple(j))
            except Exception as e:  # noqa: BLE001  (recorded, never swallowed)
                failures.append(("exception",) + tuple(j) + (repr(e),))
                say(f"EXCEPTION in job {j}: {traceback.format_exc()}")

    threads = [threading.Thread(target=lane, args=(g,)) for g in (0, 1) for _ in range(LANES_PER_GPU)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    done.set()
    return failures


def gzip_ok(path):
    try:
        with gzip.open(path, "rb") as f:
            while f.read(1 << 22):
                pass
        return True
    except (OSError, EOFError):
        return False


def manifest_digest():
    return sha256(EXP2 / "code" / "code_manifest.sha256")


def verify():
    bad = []
    for line in open(EXP2 / "code" / "code_manifest.sha256"):
        digest, name = line.split(maxsplit=1)
        name = name.strip()
        if not (CODE / name).exists() or sha256(CODE / name) != digest:
            bad.append(f"code/{name}")
    for line in open(EXP2 / "SCRIPTS.sha256"):
        digest, name = line.split(maxsplit=1)
        name = name.strip()
        if not (SCRIPTS / name).exists() or sha256(SCRIPTS / name) != digest:
            bad.append(f"scripts/{name}")
    if bad:
        stop(f"staged files differ from their manifests: {bad}")
    say("verify: staged code and scripts equal their manifests")


def passed_with(path, **match):
    if not path.exists():
        return False
    rec = json.loads(path.read_text())
    return bool(rec.get("passed")) and all(rec.get(k) == v for k, v in match.items())


# ------------------------------------------------------------------------------------------------- the steps
def check_scorer():
    match = dict(scorer_sha256=sha256(SCRIPTS / "score_exp2.py"),
                 kitlib_sha256=sha256(CODE / "class_kit" / "kitlib.py"))
    if passed_with(RES / "gate_E-e.json", **match):
        return
    wait_free()
    rc = run([PY, SCRIPTS / "score_exp2.py", "check_scorer"], LOGS / "score.log", 4)
    say(f"gate E-e exit {rc}")
    if rc or not passed_with(RES / "gate_E-e.json", **match):
        stop("gate E-e failed (the scorer does not reproduce the stored B0 scores)")


def copy_extra():
    """The two 0.1% titration sets, added later, with the checks of gate E-b."""
    gate = RES / "gate_E-b_amend1.json"
    if passed_with(gate):
        return
    wait_free()
    from copy_data import SRC, listing  # the hashed gate E-b script
    before = listing(SRC)
    sets = []
    for s in TITR_EXTRA:
        src, dst = SRC / "partA_variants" / s, DATA / s
        if dst.exists():
            stop(f"{dst} exists without a passed {gate.name}; not overwritten")
        shutil.copytree(src, dst)
        contract = json.loads((dst / "dataset_contract.json").read_text())
        if Path(contract["counts_path"]).is_absolute():
            stop(f"{s}: unexpected absolute counts_path")
        digest = sha256(dst / contract["counts_path"])
        sets.append(dict(set=s, source=str(src), counts_sha256=digest, contract_sha256=contract["counts_sha256"],
                         equal=digest == contract["counts_sha256"]))
    after = listing(SRC)
    rec = dict(sets=sets, exp1_listing_files=len(before), exp1_listing_unchanged=before == after,
               passed=all(x["equal"] for x in sets) and before == after and len(sets) == 2)
    gate.write_text(json.dumps(rec, indent=1) + "\n")
    say(f"gate E-b (0.1% sets) {'passed' if rec['passed'] else 'FAILED'}")
    if not rec["passed"]:
        stop("gate E-b (0.1% sets) failed")


def tests():
    rec_path, digest = RES / "gate_E-a_tests.json", manifest_digest()
    if passed_with(rec_path, code_manifest_sha256=digest):
        return
    wait_free()
    t0 = time.time()
    rc = run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"], LOGS / "tests.log", 4, None, cwd=CODE)
    tail = open(LOGS / "tests.log").read().strip().splitlines()[-1:]
    rec = dict(exit=rc, summary=tail, code_manifest_sha256=digest, seconds=round(time.time() - t0), passed=rc == 0)
    rec_path.write_text(json.dumps(rec, indent=1) + "\n")
    say(f"gate E-a tests: exit {rc} {tail}")
    if rc:
        stop("gate E-a failed (package tests)")


def smoke():
    rec_path, digest = RES / "gate_E-a_smoke.json", manifest_digest()
    if passed_with(rec_path, code_manifest_sha256=digest):
        return
    wait_free()
    work = EXP2 / "gpu_smoke" / time.strftime("%Y%m%dT%H%M%S")
    work.mkdir(parents=True)
    rc = run([PY, SCRIPTS / "gpu_smoke_exp2.py", work], LOGS / "gpu_smoke.log", 4, 0, kind="smoke")
    res = json.loads((work / "gpu_smoke.json").read_text()) if (work / "gpu_smoke.json").exists() else {}
    rec = dict(exit=rc, folder=str(work), result=res, code_manifest_sha256=digest,
               passed=rc == 0 and bool(res.get("passed")))
    rec_path.write_text(json.dumps(rec, indent=1) + "\n")
    say(f"gate E-a GPU smoke: exit {rc}, passed {rec['passed']}")
    if not rec["passed"]:
        stop("gate E-a failed (GPU smoke of B0, A2, G1 on toy data)")


def cvae_complete(s):
    m = RUNS / s / "execution_manifest.json"
    return m.exists() and json.loads(m.read_text()).get("status") == "complete"


def cvae_job(j, gpu):
    (s,) = j
    for attempt in range(1, ATTEMPTS + 1):
        if cvae_complete(s):
            return 0
        cmd = [PY, "-m", "nbcvae", "train", "--dataset-contract", spec(s)["contract"], "--output-dir", RUNS / s,
               "--device", "cuda:0", "--no-stress", "--reduced-comparators", "--outer-folds", OUTER_FOLDS[s]]
        if (RUNS / s).exists():
            cmd.append("--resume")
        t0 = time.time()
        rc = run(cmd, LOGS / f"cvae_{s}.log", 4, gpu, kind="cvae")
        stamp(s, "cvae", "-", "cvae", f"cuda:{gpu}", time.time() - t0, rc)
        say(f"cvae {s} attempt {attempt} cuda:{gpu} exit {rc} {time.time() - t0:.0f}s; job-hours {job_hours():.2f}")
        if cvae_complete(s):
            return 0
        if STOP.is_set():
            break
        time.sleep(60)
    return 1


def cvae():
    sets = CITE + TITR + TITR_EXTRA
    if all(cvae_complete(s) for s in sets) and passed_with(RES / "gate_E-c.json", sets=sorted(sets)):
        return
    wait_free()
    say("CVAE runs start")
    fails = lanes([(s,) for s in sets], cvae_job)
    if CAP_HIT.is_set():
        stop(f"cap of {CAP_HOURS} GPU job-hours reached during the CVAE runs; nothing scored")
    report = {}
    for s in sets:
        m = json.loads((RUNS / s / "execution_manifest.json").read_text()) if cvae_complete(s) else {}
        folds = sorted(p.name for p in (RUNS / s).glob("fold_*"))
        ok = bool(m) and m.get("n_completed_outer_folds") == m.get("n_expected_outer_folds") == OUTER_FOLDS[s] \
            and m.get("all_upstream_audits_passed") is True \
            and all((RUNS / s / f / "fold_complete.json").exists() for f in folds) \
            and all((RUNS / s / f / "fit_genealogy.json").exists() for f in folds) and len(folds) == OUTER_FOLDS[s]
        report[s] = dict(folds_completed=m.get("n_completed_outer_folds"),
                         folds_expected=m.get("n_expected_outer_folds"),
                         audits_passed=m.get("all_upstream_audits_passed"), fold_folders=len(folds), passed=ok)
    gate = dict(sets=sorted(sets), per_set=report, failures=fails, job_hours_so_far=job_hours(),
                passed=not fails and all(r["passed"] for r in report.values()))
    (RES / "gate_E-c.json").write_text(json.dumps(gate, indent=1) + "\n")
    say(f"gate E-c {'passed' if gate['passed'] else 'FAILED'}; job-hours {job_hours():.2f}")
    if not gate["passed"]:
        stop("gate E-c failed (CVAE runs on the copied Experiment 1 sets)")


def featcheck():
    if passed_with(RES / "gate_E-g.json", featcheck_sha256=sha256(SCRIPTS / "featcheck_exp2.py"),
                   code_manifest_sha256=manifest_digest()):
        return
    wait_free()
    rc = run([PY, SCRIPTS / "featcheck_exp2.py", manifest_digest()], LOGS / "featcheck.log", 4, 0, kind="featcheck")
    say(f"gate E-g exit {rc}")
    if rc:
        stop("gate E-g failed (CVAE fits G1 reads, or the stored-latent check)")


def trained(s, arm, root, folds=None):
    d = members_dir(s, arm, root)
    return all((d / f / "mlp_members_complete.json").exists() for f in (folds or folds_of(s)))


def folds_of(s):
    return [r["outer"] for r in json.loads((Path(spec(s)["run"]) / "donor_roles.json").read_text())["outer_folds"]]


def train(s, arm, root, gpu, folds=None, step="train"):
    """At most ATTEMPTS tries; 0 only when every requested fold has its completion marker."""
    for attempt in range(1, ATTEMPTS + 1):
        if trained(s, arm, root, folds):
            return 0
        sp = spec(s)
        cmd = [PY, "-m", "nbcvae", "members", "--contract", sp["contract"], "--run", sp["run"], "--output-dir",
               members_dir(s, arm, root), "--arm", arm, "--seeds", ",".join(map(str, ROOTS[root])), "--device",
               "cuda:0"]
        if folds:
            cmd += ["--folds"] + list(folds)
        t0 = time.time()
        rc = run(cmd, LOGS / f"train_{s}_{arm}_{root}.log", 4, gpu, kind=step)
        stamp(s, arm, root, step, f"cuda:{gpu}", time.time() - t0, rc)
        say(f"{step} {s} {arm} {root}{' ' + ','.join(folds) if folds else ''} attempt {attempt} cuda:{gpu} exit {rc} "
            f"{time.time() - t0:.0f}s; job-hours {job_hours():.2f}")
        if trained(s, arm, root, folds):
            return 0
        if STOP.is_set():
            break
        time.sleep(60)
    return 1


def view(s, arm, root):
    """The run with its MLP families replaced by the arm's (B0's own for arm B0)."""
    src, dst = Path(spec(s)["run"]), OUT / s / "view" / arm / f"root_{root}"

    def link(target, name):
        if name.is_symlink():
            if name.resolve() == target.resolve():
                return
            name.unlink()
        name.symlink_to(target.resolve())

    dst.mkdir(parents=True, exist_ok=True)
    for entry in src.iterdir():
        if not entry.name.startswith("fold_"):
            link(entry, dst / entry.name)
    for fold in folds_of(s):
        (dst / fold).mkdir(exist_ok=True)
        for entry in (src / fold).iterdir():
            if entry.name not in MLP + ["gtx"]:
                link(entry, dst / fold / entry.name)
        for fam in MLP:
            target = members_dir(s, arm, root) / fold / fam
            if not target.is_dir():
                raise FileNotFoundError(target)
            link(target, dst / fold / fam)
    return dst


def readout(s, arm, root):
    """`nbcvae library` on the view; complete only when READOUT_OK.json exists (exit 0 and a readable file)."""
    out = lib_dir(s, arm, root)
    marker = out / "READOUT_OK.json"
    for attempt in range(1, ATTEMPTS + 1):
        if marker.exists():
            return 0
        wait_exp1()
        if STOP.is_set():
            return 1
        cmd = [PY, "-m", "nbcvae", "library", "--contract", spec(s)["contract"], "--run",
               f"V00={view(s, arm, root)}", "--output-dir", out, "--families", ",".join(["former", "raw"] + MLP),
               "--calibration", "every_donor_bound"]
        t0 = time.time()
        rc = run(cmd, LOGS / f"library_{s}_{arm}_{root}.log", 4)
        stamp(s, arm, root, "library", "cpu", time.time() - t0, rc)
        pred = out / "library_predictions.csv.gz"
        ok = rc == 0 and pred.exists() and gzip_ok(pred)
        say(f"readout {s} {arm} {root} attempt {attempt} exit {rc} readable {ok} {time.time() - t0:.0f}s")
        if ok:
            marker.write_text(json.dumps(dict(exit=rc, time=time.strftime("%F %T"), sha256=sha256(pred))) + "\n")
            return 0
        time.sleep(60)
    return 1


def fold_seconds(base, fold="fold_00"):
    """Fit seconds of one fold: the families' `seconds`, plus G1's feature seconds once per fit."""
    total, gen = 0.0, {}
    for p in (base / fold).glob("*/complete/*.json"):
        r = json.loads(p.read_text())
        total += r["seconds"]
        gen[r["fit"]] = max(gen.get(r["fit"], 0.0), r.get("generative_seconds", 0.0))
    return total + sum(gen.values())


def timing():
    """Gate E-f: fold_00 of TIMING_SETS for every arm at root A (into the real member folders, reused later)."""
    if passed_with(RES / "gate_E-f.json"):
        return
    wait_free()
    say("timing gate start")
    jobs = [(s, arm) for s in TIMING_SETS for arm in ARMS]
    fails = lanes(jobs, lambda j, gpu: train(j[0], j[1], "A", gpu, folds=["fold_00"], step="timing"))
    if fails or CAP_HIT.is_set():
        stop(f"timing jobs failed: {fails}")
    sec = {(s, a): fold_seconds(members_dir(s, a, "A")) for s, a in jobs}
    if any(v <= 0 for v in sec.values()):
        stop(f"timing: a timed fold has no recorded seconds: {sec}")
    # load factor: B0's fold_00 now against the model tests' stored B0 fold_00 (same sets, same code path)
    stored = sum(fold_seconds(MT_OUT / s / "members" / "B0" / "root_A") for s in ("ifnb_clean", "lake_epi_devA"))
    now = sum(sec[s, "B0"] for s in ("ifnb_clean", "lake_epi_devA"))
    load_factor = now / stored
    mt_wall = {}
    for r in csv.reader(open(MT_WALL)):
        if r[1] == "B0" and r[2] == "A" and r[3] == "train" and r[0] in DEV:
            mt_wall[r[0]] = float(r[5])
    missing = sorted(set(DEV) - set(mt_wall))
    if missing:
        stop(f"timing: no model-tests B0 walltime for {missing}")
    proj = {}
    for a in ARMS:
        ratio_dev = sum(sec[s, a] for s in ("ifnb_clean", "lake_epi_devA")) / now
        dev = sum(mt_wall[s] for s in DEV) * load_factor * ratio_dev
        exp1 = 0.0
        for s in EXP1:
            rep = "citeseq_clean" if s in CITE else "g2_nb_noise00_s41_c3000__Common_A__p1.0"
            exp1 += sec[rep, a] * OUTER_FOLDS[s] * 1.15  # 15% for loading and writing outside the fits
        proj[a] = dict(ratio_dev=ratio_dev, dev_hours=3 * dev / 3600, exp1_hours=3 * exp1 / 3600)
    cvae_hours = sum(float(r[5]) for r in csv.reader(open(LOGS / "walltime.csv")) if r[3] == "cvae") / 3600
    total = cvae_hours + sum(p["dev_hours"] + p["exp1_hours"] for p in proj.values())
    report = dict(fold_seconds={f"{s}|{a}": v for (s, a), v in sec.items()}, stored_b0_fold_seconds=stored,
                  load_factor=load_factor, model_tests_b0_walltime=mt_wall, arms=proj, cvae_hours=cvae_hours,
                  projected_total_hours=total, cap_hours=CAP_HOURS, passed=total <= CAP_HOURS,
                  job_hours_so_far=job_hours())
    (RES / "gate_E-f.json").write_text(json.dumps(report, indent=1) + "\n")
    say(f"gate E-f: projected {total:.1f} job-hours against the cap {CAP_HOURS}: "
        f"{'passed' if report['passed'] else 'FAILED'}")
    if not report["passed"]:
        stop(f"gate E-f: projected {total:.1f} job-hours exceed the cap of {CAP_HOURS}")


def campaign():
    wait_free()
    jobs = sorted(((s, a, r) for s in SETS for a in ARMS for r in ROOTS),
                  key=lambda j: (-ORDER_B0[j[0]] * ORDER_ARM[j[1]], j[0], j[1], j[2]))
    say(f"RUN start: {len(jobs)} trainings; job-hours so far {job_hours():.2f}")
    pool, pending, read_fail = ThreadPoolExecutor(READOUT_LANES), [], []

    def after(s, arm, root):
        try:
            if readout(s, arm, root):
                read_fail.append(("readout", s, arm, root))
        except Exception as e:  # noqa: BLE001  (recorded, never swallowed)
            read_fail.append(("readout_exception", s, arm, root, repr(e)))
            say(f"EXCEPTION in readout {(s, arm, root)}: {traceback.format_exc()}")

    def work(j, gpu):
        rc = train(*j, gpu)
        if not rc:
            pending.append(pool.submit(after, *j))
        return rc

    fails = lanes(jobs, work)
    for f in list(pending):
        f.result()
    pool.shutdown()
    fails += read_fail
    (RES / "run_failures.json").write_text(json.dumps(fails) + "\n")
    say(f"RUN end: {len(fails)} failures; job-hours {job_hours():.2f}")
    if CAP_HIT.is_set():
        stop(f"cap of {CAP_HOURS} GPU job-hours reached; run incomplete; nothing scored")
    if fails:
        stop(f"run incomplete: {len(fails)} failures (first {fails[0]}); nothing scored")
    verify()
    wait_exp1()
    rc = run([PY, SCRIPTS / "score_exp2.py", "gate_d"], LOGS / "score.log", 4)
    if rc:
        stop("gate E-d failed (retrained B0 against the model tests' stored B0); no variant scored")
    rc = run([PY, SCRIPTS / "score_exp2.py", "score"], LOGS / "score.log", 4)
    if rc:
        stop(f"scoring exited {rc}")
    rc = run([PY, SCRIPTS / "score_exp2.py", "members"], LOGS / "score.log", 4)
    (LOGS / "EXP2_DONE").write_text(time.strftime("%F %T") + f" scored; member-level readout exit {rc}\n")
    say("EXP2_DONE")


STEPS = [check_scorer, copy_extra, tests, smoke, cvae, featcheck, timing, campaign]


def main():
    for d in (RUNS, OUT, LOGS, RES):
        d.mkdir(parents=True, exist_ok=True)
    lock = open(LOGS / "pipeline.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another pipeline_exp2.py holds logs/pipeline.lock; not started", flush=True)
        sys.exit(2)
    lock.write(str(os.getpid()))
    lock.flush()
    if sys.argv[1:] != ["all"]:
        print(__doc__)
        sys.exit(2)
    if (LOGS / "EXP2_DONE").exists():
        say("EXP2_DONE exists: nothing to do")
        return
    if (LOGS / "STOPPED").exists():
        old = LOGS / f"STOPPED_{time.strftime('%Y%m%dT%H%M%S')}"
        (LOGS / "STOPPED").rename(old)
        say(f"earlier STOPPED marker kept as {old.name}")
    signal.signal(signal.SIGTERM, on_term)
    say(f"pipeline start (pid {os.getpid()})")
    verify()
    for fn in STEPS:
        try:
            fn()
        except SystemExit:
            raise
        except Exception as e:  # noqa: BLE001
            say(f"CRASH in {fn.__name__}: {traceback.format_exc()}")
            stop(f"crash in {fn.__name__}: {e!r}")


if __name__ == "__main__":
    main()
