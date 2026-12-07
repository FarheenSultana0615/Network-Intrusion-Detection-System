"""Write run_info.json (library versions, git commit if available) next to a set of results."""
import datetime, json, os, platform, subprocess
import matplotlib, numpy, pandas, scipy, sklearn

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def git_info():
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT, timeout=10)
        if h.returncode:
            return None
        d = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=ROOT, timeout=10)
        return {"commit": h.stdout.strip(), "uncommitted_changes": bool(d.stdout.strip())}
    except Exception:
        return None


def write_run_info(out_dir, name="run_info.json", **extra):
    info = {"python": platform.python_version(), "platform": platform.platform(), "numpy": numpy.__version__,
            "pandas": pandas.__version__, "scikit-learn": sklearn.__version__, "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__, "git": git_info(),
            "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), **extra}
    json.dump(info, open(os.path.join(out_dir, name), "w"), indent=2)