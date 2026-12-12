"""Every upper-case variable a kernel workflow's scripts read is defined somewhere it can come from:
the workflow's, job's or step's env, a line written to GITHUB_ENV, an assignment or loop in a
script, or the runner's own. A variable read and never defined fails here, not hours into a run.

    python3 envcheck.py WORKFLOW.yml...
"""
import re
import sys

import yaml

RUNNER = {
    "HOME", "PATH", "PWD", "USER", "SHELL", "TMPDIR", "LANG", "LC_ALL", "IFS", "OLDPWD", "HOSTNAME",
    "CI", "RUNNER_TEMP", "RUNNER_OS", "RUNNER_ARCH", "RUNNER_NAME", "RUNNER_TOOL_CACHE", "RUNNER_WORKSPACE",
    "GITHUB_ENV", "GITHUB_OUTPUT", "GITHUB_PATH", "GITHUB_STEP_SUMMARY", "GITHUB_WORKSPACE", "GITHUB_REPOSITORY",
    "GITHUB_REPOSITORY_OWNER", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_SHA", "GITHUB_REF", "GITHUB_REF_NAME",
    "GITHUB_TOKEN", "GITHUB_SERVER_URL", "GITHUB_API_URL", "GITHUB_ACTIONS", "GITHUB_EVENT_NAME", "GITHUB_JOB",
    "GITHUB_ACTOR", "GITHUB_HEAD_REF", "GITHUB_BASE_REF", "GITHUB_EVENT_PATH", "GITHUB_ACTION", "GITHUB_WORKFLOW",
    "ImageOS", "DEBIAN_FRONTEND",
}
READ = re.compile(r"\$\{?([A-Z][A-Z0-9_]*)(?![A-Za-z0-9_])")
SET = re.compile(r"(?:^|[\s;(&|])(?:export\s+|local\s+|readonly\s+)?([A-Z][A-Z0-9_]*)=")
LOOP = re.compile(r"\b(?:for|read(?:\s+-\w+)*)\s+((?:[A-Z][A-Z0-9_]*\s*)+)")
TO_ENV = re.compile(r"([A-Z][A-Z0-9_]*)=[^\n]*>>\s*\"?\$\{?GITHUB_ENV")


def default_or_guarded(text, name):
    """${NAME:-x}, ${NAME-x}, ${NAME:=x}, ${NAME:+x}: read with its own default, never unset."""
    return re.search(r"\$\{" + name + r":?[-=+]", text) is not None


def main(paths):
    bad, unseen = 0, set()
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            flow = yaml.safe_load(handle)
        top = set((flow.get("env") or {}).keys())
        written = set()
        for job in (flow.get("jobs") or {}).values():
            for step in job.get("steps") or []:
                written |= set(TO_ENV.findall(str(step.get("run") or "")))
        for name, job in (flow.get("jobs") or {}).items():
            have = top | written | set((job.get("env") or {}).keys())
            for step in job.get("steps") or []:
                text = str(step.get("run") or "")
                if not text:
                    continue
                known = have | set((step.get("env") or {}).keys()) | set(SET.findall(text))
                for words in LOOP.findall(text):
                    known |= set(words.split())
                # A step that sources a file (". gen/unit.env") defines what it reads there: those
                # are named, not failed, since this check cannot see the file.
                sourced = re.search(r"(?:^|[;&|]\s*|\n\s*)(?:\.|source)\s+\S", text) is not None
                for read in sorted(set(READ.findall(text)) - known - RUNNER):
                    if default_or_guarded(text, read):
                        continue
                    if sourced:
                        unseen.add(read)
                        continue
                    bad += 1
                    print("%s: job %s, step %r reads %s, defined nowhere it can come from"
                          % (path, name, step.get("name") or text.splitlines()[0][:50], read))
    print("envcheck: %d unset variables read; %d read only after a sourced file: %s"
          % (bad, len(unseen), " ".join(sorted(unseen)) or "-"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
