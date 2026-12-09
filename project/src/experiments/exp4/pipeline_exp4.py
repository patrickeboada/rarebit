#!/usr/bin/env python3
"""Experiment 4 on <LAB_SERVER>: gates, trainings and readouts. The pipeline reads no score
itself; score_exp4.py checks the scorer (gate Q-c) and the per-fit inputs (gate Q-b), and scores once, at the end.

    pipeline_exp4.py all    # every step below, in order; stops at the first failed gate; safe to relaunch

Steps (a step already passed with the same staged code and scripts is skipped):
    verify        staged code equals code/code_manifest.sha256 and the scripts equal SCRIPTS.sha256 (also before
                  scoring)
    listing       gate Q-b, first listing: Experiment 2's data/, runs/, results/, out/*/members/B0, out/*/lib/{B0,A2,G1}
                  and the stored development runs (names, sizes, modification times), and the sha256 of the 75 B0
                  library_predictions files; taken before anything reads them
    check_scorer  gate Q-c: score_exp4.py check_scorer on Experiment 2's libraries
    tests         gate Q-a, CPU part: the package test suite, CUDA hidden
    smoke         gate Q-a, GPU part: gpu_smoke_exp4.py on toy data, in a fresh folder per attempt
    timing        gate Q-d: fold_00 of ifnb_clean and lake_epi_devA at root A for B0, D6 and H6, six jobs at once;
                  drift (B0 against Experiment 2's stored files) and the projection against the cap
    run           150 jobs (25 sets x roots A, B, C x arms D6, H6), each `nbcvae members --arm D6|H6`; 150 readouts;
                  gate Q-b second listing and per-fit check; the single scoring; member-level scores;
                  logs/EXP4_DONE

Launch conditions are checked before every step and job start, as in P3b's pipeline. The
cap of 40 GPU job-hours counts timing jobs and trainings, finished and running; when it is reached, running GPU jobs
are stopped, nothing is scored, and the pipeline stops. Each training and readout is tried at most twice; a job that
fails twice leaves the run incomplete and nothing is scored. One instance at a time (lock file). Stop it with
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

EXP4 = Path("<DATA_ROOT>/rarebit_exp4_20261130")
EXP2 = Path("<DATA_ROOT>/rarebit_exp2_20261124")  # read only: data, CVAE runs, stored B0, A2, G1
P3 = Path("<DATA_ROOT>/rarebit_p3_20261125")
P3B = Path("<DATA_ROOT>/rarebit_p3b_20261130")
EXP3 = Path("<DATA_ROOT>/rarebit_exp3_20261125")
WATCH = tuple(f"<DATA_ROOT>/{d}" for d in (
    "rarebit_exp1_20261124", "rarebit_exp2_20261124", "rarebit_exp3_20261125", "rarebit_p3_20261125",
    "rarebit_p3b_20261130", "rarebit_predict_20261129"))  # other Rarebit pipelines, by working folder
STRAY = (str(EXP4), str(P3B), str(P3), str(EXP2), str(EXP3))
CODE = EXP4 / "code" / "nbcvae"
OUT, LOGS, RES, SCRIPTS, TMP = (EXP4 / d for d in ("out", "logs", "results", "scripts", "tmp"))
DATA, RUNS = EXP2 / "data", EXP2 / "runs"
EXP2_OUT, EXP2_WALL, EXP2_RES = EXP2 / "out", EXP2 / "logs" / "walltime.csv", EXP2 / "results"
PY = "<DATA_ROOT>/nbcvae_model_tests_20261119/env/bin/python"
AD = Path("<LAB_STAGING>/20261115_nbcvae_algo_dev")
CPUS, LANES_PER_GPU, READOUT_LANES = "0-127", 4, 4
CAP_HOURS = 40.0
LOAD_LIMIT = 20.0
GPU_FREE_GB = 24.0  # of 48 GB per GPU
ATTEMPTS = 2
WAIT_LOG_SECONDS = 1800
CAP_POLL_SECONDS = 15
DRIFT_IDENTICAL_MIN, DRIFT_FILES, DRIFT_AGREEMENT = 150, 160, 0.99
sys.path.insert(0, str(AD / "scripts"))
import sets as devsets  # noqa: E402

ROOTS = {"A": (2718, 16180, 31415, 27182, 14142), "B": (10007, 20011, 30011, 40009, 50021),
         "C": (60013, 70001, 80021, 90001, 100003)}
ARMS = ["D6", "H6"]
MLP = ["e7", "e8", "gate", "e8gate"]
G2_DEV = [f"g2_{g}_noise{n}_s{s}" for n in ("00", "20") for g in ("nb", "lnzi") for s in ("11", "12")]
LAKE = ["lake_epi_devA", "lake_epi_devB"]
DEV = ["ifnb_clean", "ifnb_uni20", "ifnb_nbr20"] + LAKE + G2_DEV
TITR = [f"g2_nb_noise00_s{s}_c3000__Common_A__p{p}" for s in (41, 42) for p in ("2.5", "1.0", "0.5", "0.25")]
TITR_EXTRA = [f"g2_nb_noise00_s{s}_c3000__Common_A__p0.1" for s in (41, 42)]
CITE = ["citeseq_clean", "citeseq_noise20"]
EXP1 = TITR + TITR_EXTRA + CITE
SETS = DEV + EXP1
TIMING_SETS = ["ifnb_clean", "lake_epi_devA"]
GPU_STEPS = ("timing", "train")
LOCK = threading.Lock()
RUNNING = {}
STOP = threading.Event()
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


def lib_dir(s, arm, root):
    return OUT / s / "lib" / arm / f"root_{root}"


def env(threads, gpu=None):
    e = dict(os.environ, PYTHONPATH=str(CODE / "src"), OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
             OPENBLAS_NUM_THREADS=str(threads), NUMEXPR_NUM_THREADS=str(threads), NBCVAE_TORCH_THREADS=str(threads))
    for key in ("TMPDIR", "TMP", "TEMP"):  # temporary files and caches go to EXP4/tmp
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
    return sha256(EXP4 / "code" / "code_manifest.sha256")


def verify():
    bad = []
    for line in open(EXP4 / "code" / "code_manifest.sha256"):
        digest, name = line.split(maxsplit=1)
        name = name.strip()
        if not (CODE / name).exists() or sha256(CODE / name) != digest:
            bad.append(f"code/{name}")
    for line in open(EXP4 / "SCRIPTS.sha256"):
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


def folds_of(s):
    return [r["outer"] for r in json.loads((Path(spec(s)["run"]) / "donor_roles.json").read_text())["outer_folds"]]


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


def members_dir(s, arm, root, base=None):
    return (OUT if base is None else base) / s / "members" / arm / f"root_{root}"


def listing():
    """Name -> [size, modification time in ns] of every Experiment 2 file read in place."""
    tops = [DATA, RUNS, EXP2_RES] + [Path(spec(s)["run"]) for s in DEV]
    tops += [EXP2_OUT / s / "members" / "B0" for s in SETS]
    tops += [EXP2_OUT / s / "lib" / a for s in SETS for a in ("B0", "A2", "G1")]
    rec = {}
    for top in tops:
        for dirpath, _, names in os.walk(top):
            for n in names:
                st = os.lstat(os.path.join(dirpath, n))
                rec[os.path.join(dirpath, n)] = [st.st_size, st.st_mtime_ns]
    return rec


def b0_library_hashes():
    return {f"{s}|{r}": sha256(EXP2_OUT / s / "lib" / "B0" / f"root_{r}" / "library_predictions.csv.gz")
            for s in SETS for r in ROOTS}


def listing_before():
    path = RES / "read_in_place_listing_before.json"
    if not path.exists():
        rec = listing()
        hashes = b0_library_hashes()
        path.write_text(json.dumps(dict(time=time.strftime("%F %T"), files=rec, b0_library_sha256=hashes)) + "\n")
        say(f"gate Q-b first listing: {len(rec)} files read in place; {len(hashes)} B0 libraries hashed")


def listing_check():
    """Gate Q-b, second listing: a difference holds the scoring."""
    before = json.loads((RES / "read_in_place_listing_before.json").read_text())
    after, hashes = listing(), b0_library_hashes()
    diff = sorted(k for k in set(before["files"]) | set(after) if before["files"].get(k) != after.get(k))
    hdiff = sorted(k for k in hashes if before["b0_library_sha256"].get(k) != hashes[k])
    rec = dict(time=time.strftime("%F %T"), files_before=len(before["files"]), files_after=len(after),
               differences=len(diff), first_differences=diff[:20], b0_library_differences=hdiff,
               passed=not diff and not hdiff)
    (RES / "gate_Q-b_listing.json").write_text(json.dumps(rec, indent=1) + "\n")
    say(f"gate Q-b second listing: {'unchanged' if rec['passed'] else f'{len(diff)} files and {len(hdiff)} B0 libraries DIFFER'}")
    return rec["passed"]


def check_scorer():
    match = dict(scorer_sha256=sha256(SCRIPTS / "score_exp4.py"),
                 kitlib_sha256=sha256(CODE / "class_kit" / "kitlib.py"))
    if passed_with(RES / "gate_Q-c.json", **match):
        return
    wait_free()
    rc = run([PY, SCRIPTS / "score_exp4.py", "check_scorer"], LOGS / "score.log", 4)
    say(f"gate Q-c exit {rc}")
    if rc or not passed_with(RES / "gate_Q-c.json", **match):
        stop("gate Q-c failed (the scorer does not reproduce Experiment 2's scores and rules)")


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
    if passed_with(rec_path, code_manifest_sha256=digest, smoke_sha256=sha256(SCRIPTS / "gpu_smoke_exp4.py")):
        return
    wait_free()
    work = EXP4 / "gpu_smoke" / time.strftime("%Y%m%dT%H%M%S")
    work.mkdir(parents=True)
    rc = run([PY, SCRIPTS / "gpu_smoke_exp4.py", work], LOGS / "gpu_smoke.log", 4, 0, kind="smoke")
    res = json.loads((work / "gpu_smoke.json").read_text()) if (work / "gpu_smoke.json").exists() else {}
    rec = dict(exit=rc, folder=str(work), result=res, code_manifest_sha256=digest,
               smoke_sha256=sha256(SCRIPTS / "gpu_smoke_exp4.py"), passed=rc == 0 and bool(res.get("passed")))
    rec_path.write_text(json.dumps(rec, indent=1) + "\n")
    say(f"gate Q-a GPU smoke: exit {rc}, passed {rec['passed']}")
    if not rec["passed"]:
        stop("gate Q-a failed (GPU smoke of B0, D6 and H6 on toy data)")


def trained(s, arm, root, folds=None):
    return all((members_dir(s, arm, root) / f / "mlp_members_complete.json").exists() for f in (folds or folds_of(s)))


def train(s, arm, root, gpu, folds=None, step="train"):
    """One arm in one job; at most ATTEMPTS tries; 0 only when every requested fold is complete."""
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


def fold_seconds(base, fold="fold_00"):
    """Fit seconds of one fold: the completion records' `seconds`, summed over the four families and four fits."""
    return sum(json.loads(p.read_text())["seconds"] for p in (base / fold).glob("*/complete/*.json"))


def exp2_b0_hours():
    """Experiment 2's B0 GPU walltime (timing and train steps) per (set, root), in hours."""
    hours = {}
    for r in csv.reader(open(EXP2_WALL)):
        if r[1] == "B0" and r[3] in ("timing", "train"):
            hours[r[0], r[2]] = hours.get((r[0], r[2]), 0.0) + float(r[5]) / 3600
    return hours


def drift():
    """B0 retrained now on fold_00 of the timing sets at root A against Experiment 2's stored files."""
    res = dict(compared=0, identical=0, min_call_agreement=1.0, differing=[])
    for s in TIMING_SETS:
        theirs = members_dir(s, "B0", "A", EXP2_OUT) / "fold_00"
        mine = members_dir(s, "B0", "A") / "fold_00"
        for f in sorted(theirs.glob("*/seed_*/*/predictions.npz")):
            rel = f.relative_to(theirs)
            res["compared"] += 1
            if not (mine / rel).exists():
                res["min_call_agreement"] = 0.0
                res["differing"].append(f"{s}/{rel} missing")
                continue
            a, b = np.load(f), np.load(mine / rel)
            same = np.array_equal(a["rows"], b["rows"]) and np.array_equal(a["probability"], b["probability"])
            res["identical"] += int(same)
            agree = float((a["probability"].argmax(1) == b["probability"].argmax(1)).mean()) \
                if np.array_equal(a["rows"], b["rows"]) else 0.0
            res["min_call_agreement"] = min(res["min_call_agreement"], agree)
            if not same:
                res["differing"].append(f"{s}/{rel} agreement {agree:.4f}")
    res["differing"] = res["differing"][:20]
    res["passed"] = (res["compared"] == DRIFT_FILES and res["identical"] >= DRIFT_IDENTICAL_MIN
                     and res["min_call_agreement"] >= DRIFT_AGREEMENT)
    return res


def timing():
    """Gate Q-d: fold_00 of TIMING_SETS at root A for B0, D6 and H6 (six jobs at once). Drift: B0's 160 files
    against Experiment 2's (at least 150 bit-identical, calls agreeing on at least 99% of cells in every file).
    Projection: Experiment 2's B0 GPU job-hours over the 75 pairs x (a_D6 + a_H6) + timing hours spent, with a =
    the arm's fold_00 seconds / B0's fold_00 seconds, both measured now."""
    rec_path = RES / "gate_Q-d.json"
    if passed_with(rec_path, code_manifest_sha256=manifest_digest()):
        return
    wait_free()
    say("timing gate start")
    jobs = [(s, a) for s in TIMING_SETS for a in ["B0"] + ARMS]
    fails = lanes(jobs, lambda j, gpu: train(j[0], j[1], "A", gpu, folds=["fold_00"], step="timing"))
    if fails or CAP_HIT.is_set():
        stop(f"timing jobs failed: {fails}")
    d = drift()
    b0_now = sum(fold_seconds(members_dir(s, "B0", "A")) for s in TIMING_SETS)
    arm_now = {a: sum(fold_seconds(members_dir(s, a, "A")) for s in TIMING_SETS) for a in ARMS}
    if min([b0_now] + list(arm_now.values())) <= 0:
        stop(f"timing: a timed fold has no recorded seconds: {b0_now} {arm_now}")
    ratio = {a: arm_now[a] / b0_now for a in ARMS}
    hours = exp2_b0_hours()
    missing = sorted(f"{s}|{r}" for s in SETS for r in ROOTS if (s, r) not in hours)
    if missing:
        stop(f"timing: no Experiment 2 B0 walltime for {missing[:5]}")
    base = sum(hours[s, r] for s in SETS for r in ROOTS)
    spent = job_hours()
    projected = base * sum(ratio.values()) + spent
    report = dict(drift=d, b0_fold_seconds_now=b0_now, arm_fold_seconds_now=arm_now, ratios=ratio,
                  exp2_b0_job_hours=base, timing_job_hours=spent, projected_job_hours=projected, cap_hours=CAP_HOURS,
                  within_cap=projected <= CAP_HOURS, passed=d["passed"] and projected <= CAP_HOURS,
                  code_manifest_sha256=manifest_digest())
    rec_path.write_text(json.dumps(report, indent=1) + "\n")
    say(f"gate Q-d: drift {d['identical']} of {d['compared']} B0 files identical, lowest call agreement "
        f"{d['min_call_agreement']:.4f}; ratios {ratio}; projected {projected:.1f} job-hours against the cap "
        f"{CAP_HOURS}: {'passed' if report['passed'] else 'FAILED'}")
    if not d["passed"]:
        stop("gate Q-d: B0 retrained now does not match Experiment 2's stored files; the run stops before the main "
             "jobs and nothing is scored (going on would need an amendment)")
    if projected > CAP_HOURS:
        stop(f"gate Q-d: projected {projected:.1f} job-hours exceed the cap of {CAP_HOURS}")


def campaign():
    wait_free()
    hours = exp2_b0_hours()
    jobs = sorted(((s, a, r) for s in SETS for a in ARMS for r in ROOTS),
                  key=lambda j: (j[0] not in LAKE, -hours.get((j[0], j[2]), 0.0), j[0], j[1], j[2]))
    say(f"RUN start: {len(jobs)} trainings; job-hours so far {job_hours():.2f}")
    pool, pending, read_fail = ThreadPoolExecutor(READOUT_LANES), [], []

    def after(s, arm, root):
        try:
            if readout(s, arm, root):
                read_fail.append(("readout", s, arm, root))
        except Exception as e:  # noqa: BLE001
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
    if not listing_check():
        stop("gate Q-b: Experiment 2's files changed since the first listing; no arm is scored (held)",
             marker="HELD")
    wait_watch()
    rc = run([PY, SCRIPTS / "score_exp4.py", "check_fits"], LOGS / "score.log", 4)
    if rc:
        stop("gate Q-b: an arm fit's inputs differ from stored B0's; those sets are held and no arm is scored "
             "(results/gate_Q-b_fits.json)", marker="HELD")
    rc = run([PY, SCRIPTS / "score_exp4.py", "score"], LOGS / "score.log", 4)
    if rc:
        stop(f"scoring exited {rc}")
    rc = run([PY, SCRIPTS / "score_exp4.py", "members"], LOGS / "score.log", 4)
    (LOGS / "EXP4_DONE").write_text(time.strftime("%F %T") + f" scored; member-level readout exit {rc}\n")
    say("EXP4_DONE")


STEPS = [check_scorer, tests, smoke, timing, campaign]


def main():
    for d in (OUT, LOGS, RES, TMP):
        d.mkdir(parents=True, exist_ok=True)
    lock = open(LOGS / "pipeline.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another pipeline_exp4.py holds logs/pipeline.lock; not started", flush=True)
        sys.exit(2)
    lock.write(str(os.getpid()))
    lock.flush()
    if sys.argv[1:] != ["all"]:
        print(__doc__)
        sys.exit(2)
    for marker in ("EXP4_DONE", "HELD"):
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
