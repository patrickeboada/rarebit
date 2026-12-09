#!/usr/bin/env python3
"""P3: trainings, readouts and gates on <LAB_SERVER>. The pipeline reads no score itself;
score_p3.py checks the scorer (gate P-c) and B0* (gate P-b), and scores once, at the end.

    pipeline_p3.py all    # every step below, in order; stops at the first failed gate; safe to relaunch

Steps (a step already passed with the same staged code and scripts is skipped):
    verify        staged code equals code/code_manifest.sha256 and the scripts equal SCRIPTS.sha256 (also before
                  scoring); the files in Experiment 2's data/ and runs/ and the stored development runs are listed
                  (names, sizes, modification times) once, and compared again before scoring (reported, not a gate)
    check_scorer  gate P-c: score_p3.py check_scorer on Experiment 2's libraries; redone when score_p3.py or kitlib.py
                  changed
    tests         gate P-a, CPU part: the package test suite, CUDA hidden
    smoke         gate P-a, GPU part: gpu_smoke_p3.py on toy data, in a fresh folder per attempt
    timing        gate P-d: fold_00 of ifnb_clean and lake_epi_devA at root A (B0*, R1 and R2 in one job); projection
                  against the cap
    run           75 jobs (25 sets x roots A, B, C), each `nbcvae members --arm B0 --rebalance-dirs R1=..,R2=..`
                  writing B0*, R1 and R2; 225 readouts; gate P-b; the single scoring; member-level scores;
                  logs/P3_DONE

Launch conditions: every step starts only when no process whose command line names, or whose working folder is in,
Experiment 1's or Experiment 3's folder on <LAB_SERVER> has been seen for 60 minutes (counted from the pipeline's
start at the earliest), no stray job of this or an earlier experiment runs, the 1-minute load is under 20 and both
GPUs have 24 GB free. Inside a step, every job start waits while such an Experiment 1 or 3 process runs. The cap of 25
GPU job-hours counts timing jobs and trainings, finished and running; when it is reached, running GPU jobs are
stopped, nothing is scored, and the pipeline stops. Each training and readout is tried at most twice. One instance at
a time (lock file). Stop it with `kill -TERM <pid>`: it then stops its running jobs and writes logs/STOPPED.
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

P3 = Path("<DATA_ROOT>/rarebit_p3_20261125")
EXP2 = Path("<DATA_ROOT>/rarebit_exp2_20261124")  # read only: data copies, CVAE runs, B0 times
WATCH = ("<DATA_ROOT>/rarebit_exp1_20261124", "<DATA_ROOT>/rarebit_exp3_20261125")
STRAY = (str(P3), str(EXP2), "<DATA_ROOT>/nbcvae_model_tests_20261119/out")
CODE = P3 / "code" / "nbcvae"
OUT, LOGS, RES, SCRIPTS = (P3 / d for d in ("out", "logs", "results", "scripts"))
DATA, RUNS = EXP2 / "data", EXP2 / "runs"
EXP2_OUT, EXP2_WALL = EXP2 / "out", EXP2 / "logs" / "walltime.csv"
PY = "<DATA_ROOT>/nbcvae_model_tests_20261119/env/bin/python"
AD = Path("<LAB_STAGING>/20261115_nbcvae_algo_dev")
CPUS, LANES_PER_GPU, READOUT_LANES = "0-127", 4, 4
CAP_HOURS = 25.0
LOAD_LIMIT = 20.0
GPU_FREE_GB = 24.0  # of 48 GB per GPU
ATTEMPTS = 2  # each training and readout is tried at most twice
WAIT_LOG_SECONDS = 1800
CAP_POLL_SECONDS = 15  # the cap monitor's interval
QUIET_SECONDS = 3600  # a step starts only when no Experiment 1 or 3 process was seen for this long
LAST_WATCHED = [time.time()]  # when a scan last saw an Experiment 1 or 3 process (the pipeline's start counts as one)
sys.path.insert(0, str(AD / "scripts"))
import sets as devsets  # noqa: E402  (contract and stored run of each development set)

ROOTS = {"A": (2718, 16180, 31415, 27182, 14142), "B": (10007, 20011, 30011, 40009, 50021),
         "C": (60013, 70001, 80021, 90001, 100003)}
ARMS = ["B0s", "R1", "R2"]  # B0s = B0*, the default members trained in this run; R1, R2 from the same networks
JOB_ARM = "B0s+R1+R2"  # walltime label of a training job (one job writes the three arms)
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
    """(Experiment 1 or 3 processes, stray jobs of this or an earlier experiment) as lists of (pid, command)."""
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
        if any(w in cmd or cwd == w or cwd.startswith(w + "/") for w in WATCH):
            watched.append((int(p.name), cmd[:140]))
        elif "nbcvae" in cmd and any(x in cmd for x in STRAY) and ("members" in cmd or "train" in cmd
                                                                    or "library" in cmd):
            stray.append((int(p.name), cmd[:140]))
    if watched:
        LAST_WATCHED[0] = time.time()
    return watched, stray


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
    """Wait until no Experiment 1 or 3 process has been seen for QUIET_SECONDS (a pause between two runners of an
    experiment is not its end), no stray job runs, load < LOAD_LIMIT and both GPUs are free."""
    first, last_log = True, 0.0
    while True:
        watched, stray = scan()
        load = os.getloadavg()[0]
        quiet = time.time() - LAST_WATCHED[0]
        ready = not watched and quiet >= QUIET_SECONDS and not stray and load < LOAD_LIMIT
        gpus = gpu_free_gb() if ready else []
        if ready and len(gpus) == 2 and min(gpus) >= GPU_FREE_GB:
            if not first:
                say(f"machine free: no Experiment 1 or 3 process for {quiet / 60:.0f} min, load {load:.1f}, "
                    f"GPU free GB {[round(g, 1) for g in gpus]}")
            return
        if time.time() - last_log >= WAIT_LOG_SECONDS:
            say(f"waiting: {len(watched)} Experiment 1 or 3 processes {watched[:3]}, quiet for {quiet / 60:.0f} of "
                f"{QUIET_SECONDS / 60:.0f} min, {len(stray)} stray jobs {stray[:3]}, load {load:.1f}, GPU free GB "
                f"{[round(g, 1) for g in gpus]}")
            last_log = time.time()
        first = False
        time.sleep(120)


def wait_watch():
    """Inside a step: hold a job start while any Experiment 1 or 3 process runs."""
    held, last_log = False, 0.0
    while not STOP.is_set():
        watched, _ = scan()
        if not watched:
            if held:
                say("Experiment 1 or 3 process gone; job starts resume")
            return
        if time.time() - last_log >= WAIT_LOG_SECONDS:
            say(f"job starts held: {len(watched)} Experiment 1 or 3 processes {watched[:3]}")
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
    return sha256(P3 / "code" / "code_manifest.sha256")


def verify():
    bad = []
    for line in open(P3 / "code" / "code_manifest.sha256"):
        digest, name = line.split(maxsplit=1)
        name = name.strip()
        if not (CODE / name).exists() or sha256(CODE / name) != digest:
            bad.append(f"code/{name}")
    for line in open(P3 / "SCRIPTS.sha256"):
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
    """Name -> [size, modification time in ns] of every file P3 reads in place: Experiment 2's data/ and runs/ and
    the stored development runs."""
    rec = {}
    for top in [DATA, RUNS] + [Path(spec(s)["run"]) for s in DEV]:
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
        say(f"listed {len(rec)} files read in place (Experiment 2's data/ and runs/, stored development runs)")


def listing_check():
    """Reported, not a gate: the files read in place are unchanged since the first listing."""
    before = json.loads((RES / "read_in_place_listing_before.json").read_text())["files"]
    after = listing()
    diff = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    rec = dict(time=time.strftime("%F %T"), files_before=len(before), files_after=len(after),
               unchanged=not diff, differences=len(diff), first_differences=diff[:20])
    (RES / "read_in_place_listing_check.json").write_text(json.dumps(rec, indent=1) + "\n")
    say(f"files read in place: {'unchanged' if not diff else f'{len(diff)} DIFFER (reported, not a gate)'}")


# ------------------------------------------------------------------------------------------------- the steps
def check_scorer():
    match = dict(scorer_sha256=sha256(SCRIPTS / "score_p3.py"),
                 kitlib_sha256=sha256(CODE / "class_kit" / "kitlib.py"))
    if passed_with(RES / "gate_P-c.json", **match):
        return
    wait_free()
    rc = run([PY, SCRIPTS / "score_p3.py", "check_scorer"], LOGS / "score.log", 4)
    say(f"gate P-c exit {rc}")
    if rc or not passed_with(RES / "gate_P-c.json", **match):
        stop("gate P-c failed (the scorer does not reproduce Experiment 2's scores and rules)")


def tests():
    rec_path, digest = RES / "gate_P-a_tests.json", manifest_digest()
    if passed_with(rec_path, code_manifest_sha256=digest):
        return
    wait_free()
    t0 = time.time()
    rc = run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"], LOGS / "tests.log", 4, None, cwd=CODE)
    tail = open(LOGS / "tests.log").read().strip().splitlines()[-1:]
    rec = dict(exit=rc, summary=tail, code_manifest_sha256=digest, seconds=round(time.time() - t0), passed=rc == 0)
    rec_path.write_text(json.dumps(rec, indent=1) + "\n")
    say(f"gate P-a tests: exit {rc} {tail}")
    if rc:
        stop("gate P-a failed (package tests)")


def smoke():
    rec_path, digest = RES / "gate_P-a_smoke.json", manifest_digest()
    if passed_with(rec_path, code_manifest_sha256=digest, smoke_sha256=sha256(SCRIPTS / "gpu_smoke_p3.py")):
        return
    wait_free()
    work = P3 / "gpu_smoke" / time.strftime("%Y%m%dT%H%M%S")
    work.mkdir(parents=True)
    rc = run([PY, SCRIPTS / "gpu_smoke_p3.py", work], LOGS / "gpu_smoke.log", 4, 0, kind="smoke")
    res = json.loads((work / "gpu_smoke.json").read_text()) if (work / "gpu_smoke.json").exists() else {}
    rec = dict(exit=rc, folder=str(work), result=res, code_manifest_sha256=digest,
               smoke_sha256=sha256(SCRIPTS / "gpu_smoke_p3.py"), passed=rc == 0 and bool(res.get("passed")))
    rec_path.write_text(json.dumps(rec, indent=1) + "\n")
    say(f"gate P-a GPU smoke: exit {rc}, passed {rec['passed']}")
    if not rec["passed"]:
        stop("gate P-a failed (GPU smoke of B0*, R1 and R2 on toy data)")


def folds_of(s):
    return [r["outer"] for r in json.loads((Path(spec(s)["run"]) / "donor_roles.json").read_text())["outer_folds"]]


def trained(s, root, folds=None):
    """Every requested fold of B0*, R1 and R2 has its completion marker."""
    return all((members_dir(s, arm, root) / f / "mlp_members_complete.json").exists()
               for arm in ARMS for f in (folds or folds_of(s)))


def train(s, root, gpu, folds=None, step="train"):
    """B0* with R1 and R2 in one job; at most ATTEMPTS tries; 0 only when every requested fold is complete."""
    for attempt in range(1, ATTEMPTS + 1):
        if trained(s, root, folds):
            return 0
        sp = spec(s)
        cmd = [PY, "-m", "nbcvae", "members", "--contract", sp["contract"], "--run", sp["run"], "--output-dir",
               members_dir(s, "B0s", root), "--arm", "B0", "--seeds", ",".join(map(str, ROOTS[root])), "--device",
               "cuda:0", "--rebalance-dirs", f"R1={members_dir(s, 'R1', root)},R2={members_dir(s, 'R2', root)}"]
        if folds:
            cmd += ["--folds"] + list(folds)
        t0 = time.time()
        rc = run(cmd, LOGS / f"train_{s}_{root}.log", 4, gpu, kind=step)
        stamp(s, JOB_ARM, root, step, f"cuda:{gpu}", time.time() - t0, rc)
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


def fold_seconds(base, fold="fold_00"):
    """Fit seconds of one fold: the families' `seconds` (for R1, the time of R1 and R2 together)."""
    return sum(json.loads(p.read_text())["seconds"] for p in (base / fold).glob("*/complete/*.json"))


def exp2_b0_hours():
    """Experiment 2's B0 walltime (timing and train steps) per (set, root), in hours."""
    hours = {}
    for r in csv.reader(open(EXP2_WALL)):
        if r[1] == "B0" and r[3] in ("timing", "train"):
            hours[r[0], r[2]] = hours.get((r[0], r[2]), 0.0) + float(r[5]) / 3600
    return hours


def timing():
    """Gate P-d: fold_00 of TIMING_SETS at root A (into the real member folders, reused later). Projection: Experiment
    2's B0 job-hours for the 75 jobs x the load factor (B0* fold seconds now / Experiment 2's B0 fold seconds, at
    least 1, since two timing jobs load the machine less than the run) x the re-balancing overhead ((B0* + R1 and R2
    seconds) / B0* seconds)."""
    rec_path = RES / "gate_P-d.json"
    if passed_with(rec_path, code_manifest_sha256=manifest_digest()):
        return
    wait_free()
    say("timing gate start")
    fails = lanes([(s,) for s in TIMING_SETS],
                  lambda j, gpu: train(j[0], "A", gpu, folds=["fold_00"], step="timing"))
    if fails or CAP_HIT.is_set():
        stop(f"timing jobs failed: {fails}")
    b0_now = {s: fold_seconds(members_dir(s, "B0s", "A")) for s in TIMING_SETS}
    rb_now = {s: fold_seconds(members_dir(s, "R1", "A")) for s in TIMING_SETS}
    b0_exp2 = {s: fold_seconds(EXP2_OUT / s / "members" / "B0" / "root_A") for s in TIMING_SETS}
    if min(list(b0_now.values()) + list(rb_now.values()) + list(b0_exp2.values())) <= 0:
        stop(f"timing: a timed fold has no recorded seconds: {b0_now} {rb_now} {b0_exp2}")
    load_factor = sum(b0_now.values()) / sum(b0_exp2.values())
    overhead = (sum(b0_now.values()) + sum(rb_now.values())) / sum(b0_now.values())
    hours = exp2_b0_hours()
    missing = sorted(f"{s}|{r}" for s in SETS for r in ROOTS if (s, r) not in hours)
    if missing:
        stop(f"timing: no Experiment 2 B0 walltime for {missing[:5]}")
    base = sum(hours[s, r] for s in SETS for r in ROOTS)
    projected = base * max(1.0, load_factor) * overhead
    report = dict(b0s_fold_seconds=b0_now, r1_r2_fold_seconds=rb_now, exp2_b0_fold_seconds=b0_exp2,
                  load_factor=load_factor, load_factor_used=max(1.0, load_factor), rebalance_overhead=overhead,
                  exp2_b0_job_hours=base, projected_job_hours=projected, cap_hours=CAP_HOURS,
                  passed=projected <= CAP_HOURS, job_hours_so_far=job_hours(), code_manifest_sha256=manifest_digest())
    rec_path.write_text(json.dumps(report, indent=1) + "\n")
    say(f"gate P-d: projected {projected:.1f} job-hours against the cap {CAP_HOURS}: "
        f"{'passed' if report['passed'] else 'FAILED'}")
    if not report["passed"]:
        stop(f"gate P-d: projected {projected:.1f} job-hours exceed the cap of {CAP_HOURS}")


def campaign():
    wait_free()
    hours = exp2_b0_hours()
    jobs = sorted(((s, r) for s in SETS for r in ROOTS),
                  key=lambda j: (j[0] not in LAKE, -hours.get(j, 0.0), j[0], j[1]))
    say(f"RUN start: {len(jobs)} trainings (each B0*, R1, R2); job-hours so far {job_hours():.2f}")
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
            pending.extend(pool.submit(after, j[0], arm, j[1]) for arm in ARMS)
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
    rc = run([PY, SCRIPTS / "score_p3.py", "gate_b"], LOGS / "score.log", 4)
    if rc:
        stop("gate P-b failed (B0* against Experiment 2's stored B0); no arm scored")
    rc = run([PY, SCRIPTS / "score_p3.py", "score"], LOGS / "score.log", 4)
    if rc:
        stop(f"scoring exited {rc}")
    rc = run([PY, SCRIPTS / "score_p3.py", "members"], LOGS / "score.log", 4)
    (LOGS / "P3_DONE").write_text(time.strftime("%F %T") + f" scored; member-level readout exit {rc}\n")
    say("P3_DONE")


STEPS = [check_scorer, tests, smoke, timing, campaign]


def main():
    for d in (OUT, LOGS, RES):
        d.mkdir(parents=True, exist_ok=True)
    lock = open(LOGS / "pipeline.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another pipeline_p3.py holds logs/pipeline.lock; not started", flush=True)
        sys.exit(2)
    lock.write(str(os.getpid()))
    lock.flush()
    if sys.argv[1:] != ["all"]:
        print(__doc__)
        sys.exit(2)
    if (LOGS / "P3_DONE").exists():
        say("P3_DONE exists: nothing to do")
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
