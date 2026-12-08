"""
website/app.py — Flask backend for the Bug-to-Developer Assignment System.

Loads the pre-trained XGBoost LTR model and Eclipse + Bugzilla embedding
caches once at startup, then serves real-time developer assignments via
REST API.

Usage:
    python website/app.py          # from the project root
    python app.py                  # from the website/ directory
"""

from __future__ import annotations

import os
import sys
import time
import threading

# ---------------------------------------------------------------------------
# Path setup: ensure the project root is on sys.path so `src.*` imports work
# regardless of whether we run from project root or website/ directory.
# ---------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)

# If run from within website/, we need the parent on the path
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# Also handle running from the project root directly
if os.path.basename(os.getcwd()) == "website":
    os.chdir(_PROJECT_ROOT)

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from src.router import Router, parse_github_issue_url, build_bug_from_github_issue
from src.models.bug import Bug

# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------

app = Flask(__name__, static_folder="static", static_url_path="")
CORS(app)

# ---------------------------------------------------------------------------
# Global model state (loaded once at startup)
# ---------------------------------------------------------------------------

_eclipse_router: Router | None = None
_model_ready = False
_startup_error: str | None = None


def _load_model() -> None:
    """Load the Eclipse + Bugzilla context and LTR model. Runs once at startup."""
    global _eclipse_router, _model_ready, _startup_error

    try:
        print("\n" + "=" * 60)
        print("  [Startup] Loading Bug Assignment Model...")
        print("=" * 60)

        t0 = time.time()

        # Train with Eclipse CSV + Bugzilla corpus for best accuracy
        _eclipse_router = Router(use_bugzilla=True)
        _eclipse_router.train_from_csv()

        # Load the pre-trained XGBoost Learning-to-Rank model
        ltr_path = os.path.join("models", "ltr_ranker.json")
        if os.path.exists(ltr_path):
            _eclipse_router._assigner.load_ltr_model(ltr_path)
            print(f"  [Startup] LTR model loaded from {ltr_path}")
        else:
            print(f"  [Startup] WARNING: LTR model not found at {ltr_path}")
            print("  [Startup] Falling back to WSM scoring.")

        elapsed = time.time() - t0
        print(f"\n  [Startup] Model ready in {elapsed:.1f}s")
        print("=" * 60 + "\n")

        _model_ready = True

    except Exception as e:
        _startup_error = str(e)
        print(f"\n  [Startup] FATAL: {e}")
        import traceback
        traceback.print_exc()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _developer_to_dict(dev) -> dict:
    """Serialize a Developer object to a JSON-friendly dict."""
    return {
        "id": dev.id,
        "name": dev.name,
        "experience": dev.experience,
        "fix_time": round(dev.fix_time, 1),
        "success_rate": round(dev.success_rate, 1),
        "workload": round(dev.workload, 1),
        "domain_skill": round(dev.domain_skill, 1),
        "on_leave": dev.on_leave,
    }


def _format_assignment_result(best_dev, rankings, weights, signals) -> dict:
    """Format the assignment result as a JSON-serializable dict."""
    if best_dev is None:
        return {
            "success": False,
            "error": "No assignment could be made. Insufficient historical data.",
        }

    result = {
        "success": True,
        "best_developer": _developer_to_dict(best_dev),
        "best_score": round(rankings[0][1], 4) if rankings else 0.0,
        "rankings": [
            {
                "developer": _developer_to_dict(dev),
                "score": round(score, 4),
            }
            for dev, score in rankings[:10]
        ],
        "signals": {},
    }

    if signals:
        result["signals"] = {
            k: v for k, v in signals.items()
            if not isinstance(v, (bytes, memoryview))
        }

    if weights is not None:
        labels = [
            "Experience", "Fix Time", "Success Rate",
            "Workload", "Domain Skill", "KNN Affinity",
        ]
        result["weights"] = {
            label: round(float(w), 4) for label, w in zip(labels, weights)
        }

    return result


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Serve the main page."""
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/status")
def api_status():
    """Check if the model is loaded and ready."""
    return jsonify({
        "ready": _model_ready,
        "error": _startup_error,
    })


@app.route("/api/assign/custom", methods=["POST"])
def api_assign_custom():
    """
    Assign a developer based on a custom bug description.

    Expects JSON:
        { "description": "...", "severity": "critical|normal|minor" }
    """
    if not _model_ready:
        return jsonify({
            "success": False,
            "error": "Model is still loading. Please wait...",
        }), 503

    data = request.get_json(force=True)
    description = (data.get("description") or "").strip()
    severity = (data.get("severity") or "normal").strip().lower()

    if not description:
        return jsonify({
            "success": False,
            "error": "Bug description is required.",
        }), 400

    if severity not in ("critical", "normal", "minor"):
        severity = "normal"

    bug = Bug(id=0, description=description, severity=severity, module="general")

    t0 = time.time()
    best_dev, rankings, weights, signals = _eclipse_router.assign(bug, k=5)
    latency_ms = (time.time() - t0) * 1000

    result = _format_assignment_result(best_dev, rankings, weights, signals)
    result["latency_ms"] = round(latency_ms, 1)
    result["mode"] = "custom"

    return jsonify(result)


@app.route("/api/assign/github", methods=["POST"])
def api_assign_github():
    """
    Assign a developer based on a GitHub issue URL.

    Expects JSON:
        { "url": "https://github.com/owner/repo/issues/123" }
    """
    data = request.get_json(force=True)
    url = (data.get("url") or "").strip()

    if not url:
        return jsonify({
            "success": False,
            "error": "GitHub issue URL is required.",
        }), 400

    # Parse the URL
    repo, issue_number = parse_github_issue_url(url)
    if not repo or not issue_number:
        return jsonify({
            "success": False,
            "error": "Invalid GitHub issue URL. Expected: https://github.com/owner/repo/issues/123",
        }), 400

    # Fetch the issue
    bug = build_bug_from_github_issue(repo, issue_number)
    if not bug:
        return jsonify({
            "success": False,
            "error": f"Could not fetch issue #{issue_number} from {repo}. Check the URL and try again.",
        }), 404

    # Build a GitHub-specific router (fresh developer pool per repo)
    t0 = time.time()
    try:
        github_router = Router(use_bugzilla=False)
        github_router.train_from_github(repo, limit=100)

        # Load LTR model for the GitHub router too
        ltr_path = os.path.join("models", "ltr_ranker.json")
        if os.path.exists(ltr_path):
            github_router._assigner.load_ltr_model(ltr_path)

        best_dev, rankings, weights, signals = github_router.assign(bug, k=5)

    except ValueError as e:
        return jsonify({
            "success": False,
            "error": str(e),
        }), 422

    latency_ms = (time.time() - t0) * 1000

    result = _format_assignment_result(best_dev, rankings, weights, signals)
    result["latency_ms"] = round(latency_ms, 1)
    result["mode"] = "github"
    result["issue"] = {
        "repo": repo,
        "number": int(issue_number),
        "title": bug.description[:120],
        "severity": bug.severity,
        "module": bug.module,
    }

    return jsonify(result)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Load model in a background thread so the server starts instantly
    # and the /api/status endpoint is available for polling
    loader = threading.Thread(target=_load_model, daemon=True)
    loader.start()

    print("\n  Starting Flask server on http://localhost:5000")
    print("  Model is loading in the background...\n")

    app.run(host="0.0.0.0", port=5000, debug=False)
