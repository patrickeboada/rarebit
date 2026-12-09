#!/usr/bin/env python3
"""P3b on <LAB_SERVER>: premise check (Stage 0), trainings, readouts (Stage 1). The pipeline reads no
score itself; score_p3b.py checks the scorer (gate Q-c) and B0* (gate Q-b), and scores once, at the end.

    pipeline_p3b.py all    # every step below, in order; stops at the first failed gate; safe to relaunch

Steps (a step already passed with the same staged code and scripts is skipped):
    verify        staged code equals code/code_manifest.sha256 and the scripts equal SCRIPTS.sha256 (also before
                  scoring); the files read in place (Experiment 2's data/ and runs/, the stored development runs, P3's
                  out/*/members/B0s, out/*/lib and results/) are listed (names, sizes, modification times) once, and
                  again before scoring (reported, not a gate)
    check_scorer  gate Q-c: score_p3b.py check_scorer on P3's libraries (P3's scores.csv and rules.json) and the
                  rule self-test; redone when score_p3b.py or kitlib.py changed
    stage0        gate Q-0: stage0_p3b.py on P3's stored B0* final fits (CPU); the arms that pass go to Stage 1; if
                  none passes, nothing runs on a GPU (logs/STAGE0_STOP)
    tests         gate Q-a, CPU part: the package test suite, CUDA hidden
    smoke         gate Q-a, GPU part: gpu_smoke_p3b.py on toy data, in a fresh folder per attempt
    timing        gate Q-d: fold_00 of ifnb_clean and lake_epi_devA at root A (B0* and the passing arms in one job);
                  B0*'s final-fit member predictions must equal P3's stored arrays (np.array_equal); projection
                  against the cap
    run           75 jobs (25 sets x roots A, B, C), each `nbcvae members --arm B0 --rebalance-dirs R3=..,R4=..`
                  writing B0* and the passing arms; readouts; gate Q-b; the single scoring; member-level scores;
                  logs/P3B_STAGE1_DONE

Launch conditions, checked before every step and before every job start: no process outside this pipeline whose
working folder is in another Rarebit staging folder on <LAB_SERVER> (Experiments 1 to 3, P3, the predict check); no
stray `nbcvae` `members`, `train` or `library` process that this pipeline did not start and whose command line names
P3b's, P3's, Experiment 2's or Experiment 3's folder; 1-minute load under 20; at least 24 GB free on each GPU
(torch.cuda.mem_get_info). Job starts inside a step check the first two. The cap of 28 GPU job-hours counts timing
jobs and trainings, finished and running; when it is reached, running GPU jobs are stopped, nothing is scored, and the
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
import signal
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

P3B = Path("<DATA_ROOT>/rarebit_p3b_20261130")
P3 = Path("<DATA_ROOT>/rarebit_p3_20261125")  # read only: stored B0*, libraries, scores, walltimes
EXP2 = Path("<DATA_ROOT>/rarebit_exp2_20261124")  # read only: data copies, CVAE runs
EXP3 = Path("<DATA_ROOT>/rarebit_exp3_20261125")
WATCH = tuple(f"<DATA_ROOT>/{d}" for d in (
    "rarebit_exp1_20261124", "rarebit_exp2_20261124", "rarebit_exp3_20261125", "rarebit_p3_20261125",
    "rarebit_predict_20261129"))  # other Rarebit pipelines, by working folder
STRAY = (str(P3B), str(P3), str(EXP2), str(EXP3))
CODE = P3B / "code" / "nbcvae"
OUT, LOGS, RES, SCRIPTS, TMP = (P3B / d for d in ("out", "logs", "results", "scripts", "tmp"))
DATA, RUNS = EXP2 / "data", EXP2 / "runs"
P3_OUT, P3_WALL, P3_RES = P3 / "out", P3 / "logs" / "walltime.csv", P3 / "results"
PY = "<DATA_ROOT>/nbcvae_model_tests_20261119/env/bin/python"
AD = Path("<LAB_STAGING>/20261115_nbcvae_algo_dev")
CPUS, LANES_PER_GPU, READOUT_LANES, STAGE0_LANES = "0-127", 4, 4, 6
CAP_HOURS = 28.0
LOAD_LIMIT = 20.0
GPU_FREE_GB = 24.0  # of 48 GB per GPU
ATTEMPTS = 2  # each training and readout is tried at most twice
WAIT_LOG_SECONDS = 1800
CAP_POLL_SECONDS = 15  # the cap monitor's interval
sys.path.insert(0, str(AD / "scripts"))
import sets as devsets  # noqa: E402  (contract and stored run of each development set)

ROOTS = {"A": (2718, 16180, 31415, 27182, 14142), "B": (10007, 20011, 30011, 40009, 50021),
         "C": (60013, 70001, 80021, 90001, 100003)}
TRUST_ARMS = ("R3", "R4")
MLP = ["e7", "e8", "gate", "e8gate"]
G2_DEV = [f"g2_{g}_noise{n}_s{s}" for n in ("00", "20") for g in ("nb", "lnzi") for s in ("11", "12")]
LAKE = ["lake_epi_devA", "lake_epi_devB"]
DEV = ["ifnb_clean", "ifnb_uni20", "ifnb_nbr20"] + LAKE + G2_DEV
TITR = [f"g2_nb_noise00_s{s}_c3000__Common_A__p{p}" for s in (41, 42) for p in ("2.5", "1.0", "0.5", "0.25")]
TITR_EXTRA = [f"g2_nb_noise00_s{s}_c3000__Common_A__p0.1" for s in (41, 42)]  # reported only
CITE = ["citeseq_clean", "citeseq_noise20"]
EXP1 = TITR + TITR_EXTRA + CITE  # Experiment 1's sets, as copied and run by Experiment 2
SETS = DEV + EXP1
TIMING_SETS = ["ifnb_clean", "lake_epi_devA"]
GPU_STEPS = ("timing", "train")  # walltime steps counted against the cap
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


def members_dir(s, arm, root, base=None):
    return (OUT if base is None else base) / s / "members" / arm / f"root_{root}"


def lib_dir(s, arm, root):
    return OUT / s / "lib" / arm / f"root_{root}"


def arm_list():
    """B0* and the arms that passed Stage 0 (results/stage0/stage0_decision.json)."""
    rec = json.loads((RES / "stage0" / "stage0_decision.json").read_text())
    return ["B0s"] + [a for a in TRUST_ARMS if a in rec["arms_passed"]]


def env(threads, gpu=None):
    e = dict(os.environ, PYTHONPATH=str(CODE / "src"), OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
             OPENBLAS_NUM_THREADS=str(threads), NUMEXPR_NUM_THREADS=str(threads), NBCVAE_TORCH_THREADS=str(threads))
    for key in ("TMPDIR", "TMP", "TEMP"):  # temporary files and caches go to P3B/tmp
        e[key] = str(TMP)
    for key, sub in (("XDG_CACHE_HOME", "xdg"), ("MPLCONFIGDIR", "mpl"), ("NUMBA_CACHE_DIR", "numba"),
                     ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton"),
                     ("PYTHONPYCACHEPREFIX", "pycache"), ("PIP_CACHE_DIR", "pip"), ("HF_HOME", "hf")):
        e[key] = str(TMP / "cache" / sub)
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
    """GPU job-hours: finished timing jobs and trainings, plus the running ones so far."""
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


def stop(reason, marker="STOPPED"):
    STOP.set()
    terminate()
    (LOGS / marker).write_text(f"{time.strftime('%F %T')} {reason}\n")
    say(f"{marker}: {reason}")
    sys.exit(1)


def on_term(signum, frame):
    STOP.set()
    say(f"signal {signum}: stopping running jobs")
    terminate()
    (LOGS / "STOPPED").write_text(f"{time.strftime('%F %T')} stopped by signal {signum}\n")
    say("STOPPED by signal")
    os._exit(1)


def scan():
    """(other Rarebit pipelines' processes, stray jobs) as lists of (pid, command)."""
    me = os.getpid()
    with LOCK:
        ours = set(RUNNING)
    watched, stray = [], []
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
        if any(cwd == w or cwd.startswith(w + "/") for w in WATCH):
            watched.append((int(p.name), cmd[:140]))
        elif "nbcvae" in cmd and any(x in cmd for x in STRAY) and ("members" in cmd or "train" in cmd
                                                                    or "library" in cmd):
            stray.append((int(p.name), cmd[:140]))
    return watched, stray


def gpu_free_gb():
    """Free memory (GB) of the two GPUs by torch.cuda.mem_get_info (nvidia-smi was not usable); [] on failure."""
    code = "import torch; print(' '.join(str(torch.cuda.mem_get_info(i)[0] / 1e9) for i in range(2)))"
    try:
        out = subprocess.run([PY, "-c", code], capture_output=True, text=True, timeout=180,
                             env=dict(env(1), CUDA_VISIBLE_DEVICES="0,1"))
        return [float(x) for x in out.stdout.split()]
    except (subprocess.TimeoutExpired, ValueError, OSError):
        return []


def wait_free():
    """Wait until no other Rarebit pipeline's process and no stray job runs, load < LOAD_LIMIT and both GPUs have
    GPU_FREE_GB free."""
    first, last_log = True, 0.0
    while True:
        watched, stray = scan()
        load = os.getloadavg()[0]
        ready = not watched and not stray and load < LOAD_LIMIT
        gpus = gpu_free_gb() if ready else []
        if ready and len(gpus) == 2 and min(gpus) >= GPU_FREE_GB:
            if not first:
                say(f"machine free: load {load:.1f}, GPU free GB {[round(g, 1) for g in gpus]}")
            return
        if time.time() - last_log >= WAIT_LOG_SECONDS:
            say(f"waiting: {len(watched)} other Rarebit processes {watched[:3]}, {len(stray)} stray jobs "
                f"{stray[:3]}, load {load:.1f}, GPU free GB {[round(g, 1) for g in gpus]}")
            last_log = time.time()
        first = False
        time.sleep(120)


def wait_watch():
    """Inside a step: hold a job start while another Rarebit pipeline's process or a stray job runs."""
    held, last_log = False, 0.0
    while not STOP.is_set():
        watched, stray = scan()
        if not watched and not stray:
            if held:
                say("no other Rarebit process or stray job; job starts resume")
            return
        if time.time() - last_log >= WAIT_LOG_SECONDS:
            say(f"job starts held: {len(watched)} other Rarebit processes {watched[:3]}, {len(stray)} stray jobs "
                f"{stray[:3]}")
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
            wait_watch()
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
    return sha256(P3B / "code" / "code_manifest.sha256")


def verify():
    bad = []
    for line in open(P3B / "code" / "code_manifest.sha256"):
        digest, name = line.split(maxsplit=1)
        name = name.strip()
        if not (CODE / name).exists() or sha256(CODE / name) != digest:
            bad.append(f"code/{name}")
    for line in open(P3B / "SCRIPTS.sha256"):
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


def listing():
    """Name -> [size, modification time in ns] of every file P3b reads in place: Experiment 2's data/ and runs/, the
    stored development runs, P3's out/*/members/B0s and out/*/lib, and P3's results/."""
    tops = [DATA, RUNS] + [Path(spec(s)["run"]) for s in DEV] + [P3_RES]
    tops += [P3_OUT / s / "members" / "B0s" for s in SETS] + [P3_OUT / s / "lib" for s in SETS]
    rec = {}
    for top in tops:
        for dirpath, _, names in os.walk(top):
            for n in names:
                st = os.lstat(os.path.join(dirpath, n))
                rec[os.path.join(dirpath, n)] = [st.st_size, st.st_mtime_ns]
    return rec


def listing_before():
    path = RES / "read_in_place_listing_before.json"
    if not path.exists():
        rec = listing()
        path.write_text(json.dumps(dict(time=time.strftime("%F %T"), files=rec)) + "\n")
        n_b0s = sum("/members/B0s/" in k for k in rec)
        say(f"listed {len(rec)} files read in place ({n_b0s} of them P3's stored B0* files)")


def listing_check():
    """Reported, not a gate: the files read in place are unchanged since the first listing."""
    before = json.loads((RES / "read_in_place_listing_before.json").read_text())["files"]
    after = listing()
    diff = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    rec = dict(time=time.strftime("%F %T"), files_before=len(before), files_after=len(after),
               unchanged=not diff, differences=len(diff), first_differences=diff[:20],
               p3_b0s_differences=sum("/members/B0s/" in k for k in diff))
    (RES / "read_in_place_listing_check.json").write_text(json.dumps(rec, indent=1) + "\n")
    say(f"files read in place: {'unchanged' if not diff else f'{len(diff)} DIFFER (reported, not a gate)'}")


# ------------------------------------------------------------------------------------------------- the steps
def check_scorer():
    match = dict(scorer_sha256=sha256(SCRIPTS / "score_p3b.py"),
                 kitlib_sha256=sha256(CODE / "class_kit" / "kitlib.py"))
    if passed_with(RES / "gate_Q-c.json", **match):
        return
    wait_free()
    rc = run([PY, SCRIPTS / "score_p3b.py", "check_scorer"], LOGS / "score.log", 4)
    say(f"gate Q-c exit {rc}")
    if rc or not passed_with(RES / "gate_Q-c.json", **match):
        stop("gate Q-c failed (the scorer does not reproduce P3's scores and rules, or the rule self-test failed)")


def stage0():
    rec_path = RES / "gate_Q-0.json"
    match = dict(stage0_sha256=sha256(SCRIPTS / "stage0_p3b.py"), code_manifest_sha256=manifest_digest())
    if passed_with(rec_path, **match):
        return
    if rec_path.exists():
        old = json.loads(rec_path.read_text())
        if old.get("exit") == 0 and all(old.get(k) == v for k, v in match.items()):
            stop("Stage 0 already found that neither arm qualifies; nothing runs on a GPU", marker="STAGE0_STOP")
    wait_free()
    t0 = time.time()
    rc = run([PY, SCRIPTS / "stage0_p3b.py", RES / "stage0", str(STAGE0_LANES)], LOGS / "stage0.log", 2)
    path = RES / "stage0" / "stage0_decision.json"
    dec = json.loads(path.read_text()) if rc == 0 and path.exists() else {}
    arms = dec.get("arms_passed", [])
    rec = dict(exit=rc, arms_passed=arms, decision_sha256=sha256(path) if path.exists() else None,
               seconds=round(time.time() - t0), passed=rc == 0 and bool(arms), **match)
    rec_path.write_text(json.dumps(rec, indent=1) + "\n")
    say(f"gate Q-0: exit {rc}; arms to Stage 1: {arms or 'none'}")
    if rc:
        stop(f"Stage 0 exited {rc}")
    if not arms:
        stop("Stage 0: neither arm qualifies; nothing runs on a GPU; Stage 0 is reported", marker="STAGE0_STOP")


def tests():
    rec_path, digest = RES / "gate_Q-a_tests.json", manifest_digest()
    if passed_with(rec_path, code_manifest_sha256=digest):
        return
    wait_free()
    t0 = time.time()
    rc = run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"], LOGS / "tests.log", 4, None, cwd=CODE)
    tail = open(LOGS / "tests.log").read().strip().splitlines()[-1:]
    rec = dict(exit=rc, summary=tail, code_manifest_sha256=digest, seconds=round(time.time() - t0), passed=rc == 0)
    rec_path.write_text(json.dumps(rec, indent=1) + "\n")
    say(f"gate Q-a tests: exit {rc} {tail}")
    if rc:
        stop("gate Q-a failed (package tests)")


def smoke():
    rec_path, digest = RES / "gate_Q-a_smoke.json", manifest_digest()
    if passed_with(rec_path, code_manifest_sha256=digest, smoke_sha256=sha256(SCRIPTS / "gpu_smoke_p3b.py")):
        return
    wait_free()
    work = P3B / "gpu_smoke" / time.strftime("%Y%m%dT%H%M%S")
    work.mkdir(parents=True)
    rc = run([PY, SCRIPTS / "gpu_smoke_p3b.py", work], LOGS / "gpu_smoke.log", 4, 0, kind="smoke")
    res = json.loads((work / "gpu_smoke.json").read_text()) if (work / "gpu_smoke.json").exists() else {}
    rec = dict(exit=rc, folder=str(work), result=res, code_manifest_sha256=digest,
               smoke_sha256=sha256(SCRIPTS / "gpu_smoke_p3b.py"), passed=rc == 0 and bool(res.get("passed")))
    rec_path.write_text(json.dumps(rec, indent=1) + "\n")
    say(f"gate Q-a GPU smoke: exit {rc}, passed {rec['passed']}")
    if not rec["passed"]:
        stop("gate Q-a failed (GPU smoke of B0*, R3 and R4 on toy data)")


def folds_of(s):
    return [r["outer"] for r in json.loads((Path(spec(s)["run"]) / "donor_roles.json").read_text())["outer_folds"]]


def trained(s, root, folds=None):
    """Every requested fold of B0* and the passing arms has its completion marker."""
    return all((members_dir(s, arm, root) / f / "mlp_members_complete.json").exists()
               for arm in arm_list() for f in (folds or folds_of(s)))


def train(s, root, gpu, folds=None, step="train"):
    """B0* with the passing arms in one job; at most ATTEMPTS tries; 0 only when every requested fold is complete."""
    arms = arm_list()
    for attempt in range(1, ATTEMPTS + 1):
        if trained(s, root, folds):
            return 0
        sp = spec(s)
        dirs = ",".join(f"{a}={members_dir(s, a, root)}" for a in arms[1:])
        cmd = [PY, "-m", "nbcvae", "members", "--contract", sp["contract"], "--run", sp["run"], "--output-dir",
               members_dir(s, "B0s", root), "--arm", "B0", "--seeds", ",".join(map(str, ROOTS[root])), "--device",
               "cuda:0", "--rebalance-dirs", dirs]
        if folds:
            cmd += ["--folds"] + list(folds)
        t0 = time.time()
        rc = run(cmd, LOGS / f"train_{s}_{root}.log", 4, gpu, kind=step)
        stamp(s, "+".join(arms), root, step, f"cuda:{gpu}", time.time() - t0, rc)
        say(f"{step} {s} {root}{' ' + ','.join(folds) if folds else ''} attempt {attempt} cuda:{gpu} exit {rc} "
            f"{time.time() - t0:.0f}s; job-hours {job_hours():.2f}")
        if trained(s, root, folds):
            return 0
        if STOP.is_set():
            break
        time.sleep(60)
    return 1


def view(s, arm, root):
    """The run with its MLP families replaced by the arm's."""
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
        wait_watch()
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


def fold_seconds(base, fold="fold_00", trust=False):
    """Fit seconds of one fold from the completion records: the families' `seconds`; with ``trust``, plus each
    record's shared `trust_seconds` (R3 and R4 records carry the same value: add it from one arm only)."""
    recs = [json.loads(p.read_text()) for p in (base / fold).glob("*/complete/*.json")]
    return sum(r["seconds"] + (r.get("trust_seconds", 0.0) if trust else 0.0) for r in recs)


def p3_job_hours():
    """P3's walltime (timing and train steps) per (set, root), in hours."""
    hours = {}
    for r in csv.reader(open(P3_WALL)):
        if r[3] in ("timing", "train"):
            hours[r[0], r[2]] = hours.get((r[0], r[2]), 0.0) + float(r[5]) / 3600
    return hours


def equality():
    """Gate Q-d, reproduction part: B0*'s member predictions on fold_00 of the timing sets at root A against P3's
    stored arrays (np.array_equal); final fits are the gate, inner fits are reported."""
    res = dict(final_compared=0, final_equal=0, inner_compared=0, inner_equal=0, differing=[])
    for s in TIMING_SETS:
        theirs = members_dir(s, "B0s", "A", P3_OUT) / "fold_00"
        mine = members_dir(s, "B0s", "A") / "fold_00"
        for f in sorted(theirs.glob("*/seed_*/*/predictions.npz")):
            rel = f.relative_to(theirs)
            kind = "final" if rel.parts[2] == "final" else "inner"
            res[f"{kind}_compared"] += 1
            same = False
            if (mine / rel).exists():
                a, b = np.load(f), np.load(mine / rel)
                same = np.array_equal(a["rows"], b["rows"]) and np.array_equal(a["probability"], b["probability"])
            res[f"{kind}_equal"] += int(same)
            if not same:
                res["differing"].append(f"{s}/{rel}")
    res["differing"] = res["differing"][:20]
    return res


def timing():
    """Gate Q-d: fold_00 of TIMING_SETS at root A (into the real member folders, reused later).
    Reproduction: B0*'s final-fit member predictions equal P3's stored arrays (every family and seed).
    Projection: P3's GPU job-hours for the 75 jobs x the load factor (B0* fold seconds now / P3's B0* fold seconds, at
    least 1) x ((1 + a_now) / (1 + a_P3)), a = the arms' seconds over B0*'s seconds on the same folds (now: R3 and R4
    with the shared trust pass; P3: R1 and R2)."""
    rec_path = RES / "gate_Q-d.json"
    if passed_with(rec_path, code_manifest_sha256=manifest_digest(), arms=arm_list()):
        return
    wait_free()
    say("timing gate start")
    fails = lanes([(s,) for s in TIMING_SETS],
                  lambda j, gpu: train(j[0], "A", gpu, folds=["fold_00"], step="timing"))
    if fails or CAP_HIT.is_set():
        stop(f"timing jobs failed: {fails}")
    eq = equality()
    arms = arm_list()[1:]
    b0_now = {s: fold_seconds(members_dir(s, "B0s", "A")) for s in TIMING_SETS}
    arms_now = {s: sum(fold_seconds(members_dir(s, a, "A"), trust=(i == 0)) for i, a in enumerate(arms))
                for s in TIMING_SETS}
    b0_p3 = {s: fold_seconds(members_dir(s, "B0s", "A", P3_OUT)) for s in TIMING_SETS}
    r12_p3 = {s: fold_seconds(members_dir(s, "R1", "A", P3_OUT)) for s in TIMING_SETS}  # R1 records: R1 and R2
    if min(list(b0_now.values()) + list(arms_now.values()) + list(b0_p3.values()) + list(r12_p3.values())) <= 0:
        stop(f"timing: a timed fold has no recorded seconds: {b0_now} {arms_now} {b0_p3} {r12_p3}")
    load_factor = sum(b0_now.values()) / sum(b0_p3.values())
    a_now = sum(arms_now.values()) / sum(b0_now.values())
    a_p3 = sum(r12_p3.values()) / sum(b0_p3.values())
    hours = p3_job_hours()
    missing = sorted(f"{s}|{r}" for s in SETS for r in ROOTS if (s, r) not in hours)
    if missing:
        stop(f"timing: no P3 walltime for {missing[:5]}")
    base = sum(hours[s, r] for s in SETS for r in ROOTS)
    projected = base * max(1.0, load_factor) * (1 + a_now) / (1 + a_p3)
    reproduced = eq["final_compared"] == eq["final_equal"] == 2 * len(MLP) * 5
    report = dict(arms=arm_list(), equality=eq, reproduced=reproduced, b0s_fold_seconds=b0_now,
                  arms_fold_seconds=arms_now, p3_b0s_fold_seconds=b0_p3, p3_r1_r2_fold_seconds=r12_p3,
                  load_factor=load_factor, load_factor_used=max(1.0, load_factor), arms_overhead_now=a_now,
                  arms_overhead_p3=a_p3, p3_job_hours=base, projected_job_hours=projected, cap_hours=CAP_HOURS,
                  within_cap=projected <= CAP_HOURS, passed=reproduced and projected <= CAP_HOURS,
                  job_hours_so_far=job_hours(), code_manifest_sha256=manifest_digest())
    rec_path.write_text(json.dumps(report, indent=1) + "\n")
    say(f"gate Q-d: B0* final fits equal to P3's stored arrays in {eq['final_equal']} of {eq['final_compared']} "
        f"(inner {eq['inner_equal']} of {eq['inner_compared']}); projected {projected:.1f} job-hours against the "
        f"cap {CAP_HOURS}: {'passed' if report['passed'] else 'FAILED'}")
    if not reproduced:
        stop("gate Q-d: B0* does not reproduce P3's stored final-fit predictions; the run stops before the main "
             "jobs and nothing is scored (going on would need an amendment)")
    if projected > CAP_HOURS:
        stop(f"gate Q-d: projected {projected:.1f} job-hours exceed the cap of {CAP_HOURS}")


def campaign():
    wait_free()
    arms = arm_list()
    hours = p3_job_hours()
    jobs = sorted(((s, r) for s in SETS for r in ROOTS),
                  key=lambda j: (j[0] not in LAKE, -hours.get(j, 0.0), j[0], j[1]))
    say(f"RUN start: {len(jobs)} trainings (each {' + '.join(arms)}); job-hours so far {job_hours():.2f}")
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
            pending.extend(pool.submit(after, j[0], arm, j[1]) for arm in arms)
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
    listing_check()
    wait_watch()
    rc = run([PY, SCRIPTS / "score_p3b.py", "gate_b"], LOGS / "score.log", 4)
    if rc:
        stop("gate Q-b: B0* is outside 0.002 of P3's stored B0* on at least one set and root; those sets are held "
             "and no arm score is read (results/gate_Q-b.json)", marker="HELD")
    rc = run([PY, SCRIPTS / "score_p3b.py", "score"], LOGS / "score.log", 4)
    if rc:
        stop(f"scoring exited {rc}")
    rc = run([PY, SCRIPTS / "score_p3b.py", "members"], LOGS / "score.log", 4)
    (LOGS / "P3B_STAGE1_DONE").write_text(time.strftime("%F %T") + f" scored; member-level readout exit {rc}\n")
    say("P3B_STAGE1_DONE")


STEPS = [check_scorer, stage0, tests, smoke, timing, campaign]


def main():
    for d in (OUT, LOGS, RES, TMP):
        d.mkdir(parents=True, exist_ok=True)
    lock = open(LOGS / "pipeline.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another pipeline_p3b.py holds logs/pipeline.lock; not started", flush=True)
        sys.exit(2)
    lock.write(str(os.getpid()))
    lock.flush()
    if sys.argv[1:] != ["all"]:
        print(__doc__)
        sys.exit(2)
    for marker in ("P3B_STAGE1_DONE", "STAGE0_STOP", "HELD"):
        if (LOGS / marker).exists():
            say(f"{marker} exists: nothing to do")
            return
    if (LOGS / "STOPPED").exists():
        old = LOGS / f"STOPPED_{time.strftime('%Y%m%dT%H%M%S')}"
        (LOGS / "STOPPED").rename(old)
        say(f"earlier STOPPED marker kept as {old.name}")
    signal.signal(signal.SIGTERM, on_term)
    say(f"pipeline start (pid {os.getpid()})")
    verify()
    listing_before()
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
