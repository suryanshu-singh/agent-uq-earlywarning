import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).parent
RESULTS_DIR = ROOT_DIR / "results"
TASKS_PATH = ROOT_DIR / "tasks" / "tasks.json"

PROVIDER = os.getenv("PROVIDER", "gemini")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = "gemini-3.5-flash-lite"  # switched from gemini-3.6-flash: confirmed via the
# AI Studio rate-limit dashboard that the flagship 3.6-flash gets only 5 RPM / 20 RPD on this
# account, while the lite tier (3.1 or 3.5 flash-lite, same limits either way) gets 15 RPM /
# 250K TPM / 500 RPD - and unlike Groq, Gemini's free tier has no separate daily token cap,
# only the request-count ceiling. Re-check anytime at https://aistudio.google.com/rate-limit
# or with: python list_gemini_models.py

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = "openai/gpt-oss-20b"  # llama-3.3-70b-versatile has been retired from Groq's
# lineup entirely. Re-list what your key can access any time with: python list_groq_models.py
# Using the smaller 20b (not 120b) deliberately - the 120b 1-shot every task in the original
# 12-task corpus, leaving zero failure cases for the early-warning signal to predict.
# Confirmed via console.groq.com/settings/limits: 30 RPM / 8K TPM / 200K TPD.

# self-imposed caps, kept under each provider's observed free-tier RPM quota
# so the harness paces itself instead of hitting 429s and burning retry time.
GEMINI_MAX_RPM = 12  # real cap is 15 RPM on the lite tier
GROQ_MAX_RPM = 25  # real cap is 30 RPM

MAX_STEPS = 4
N_CONSISTENCY_SAMPLES = 3
MAIN_TEMPERATURE = 0.6  # raised from 0.2 - at 0.2 the model converged to the same
# interpretation of each task's missing spec detail almost every attempt, making
# 3 of 5 tasks near-deterministic (0% or 100% success) and diluting the pooled
# AUROC with task-identity confound instead of real per-trajectory calibration
# signal. Higher temperature should restore genuine trial-to-trial variance.
SAMPLING_TEMPERATURE = 0.9
SANDBOX_TIMEOUT_SECONDS = 5

# set TASK_LIMIT=2 (env var) to run a fast smoke test on a couple of tasks
# instead of the full corpus while iterating on the harness itself
TASK_LIMIT = int(os.getenv("TASK_LIMIT")) if os.getenv("TASK_LIMIT") else None

# set TASK_FILTER=task_id_a,task_id_b (env var, comma-separated) to restrict
# eval.analyze to specific task ids - e.g. excluding tasks whose success rate
# turned out to be 0% or 100%, which have no within-task outcome variance for
# any signal to predict and would otherwise just add task-identity confound
# to a pooled AUROC
TASK_FILTER = os.getenv("TASK_FILTER").split(",") if os.getenv("TASK_FILTER") else None
