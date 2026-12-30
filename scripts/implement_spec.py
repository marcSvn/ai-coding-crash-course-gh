#!/usr/bin/env python3
"""Implement a GitHub spec using a deterministic scheduler and Codex agents.

Examples (run from a clone of the course repository):
    python3 scripts/implement_spec.py 4 --plan --include-closed
    python3 scripts/implement_spec.py 4 --include-closed --max-parallel 2
    python3 scripts/implement_spec.py 2 --repo marcSvn/ai-coding-crash-course-gh
    python3 scripts/implement_spec.py --resume /path/to/run-directory

Requires Python 3.10+, git, authenticated gh and Codex CLIs, Node and npm.
Run directories contain the issue snapshot, worktrees, state and agent logs.
The original checkout is left alone. --publish opts into pushing to origin
and managing a draft PR against the issue repository's default branch.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import fcntl
import hashlib
import json
import re
import subprocess
import sys
import uuid
from pathlib import Path


DEFAULT_REPO = "ai-hero-dev/ai-coding-crash-course"
ISSUE_FIELDS = "number,title,body,state,url,comments"
REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "findings": {"type": "array", "items": {
            "type": "object",
            "properties": {"title": {"type": "string"}, "detail": {"type": "string"}},
            "required": ["title", "detail"], "additionalProperties": False,
        }},
    },
    "required": ["summary", "findings"],
    "additionalProperties": False,
}
QA_SCHEMA = {
    "type": "object",
    "properties": {"passed": {"type": "boolean"}, "summary": {"type": "string"}},
    "required": ["passed", "summary"], "additionalProperties": False,
}


class WorkflowError(RuntimeError):
    pass


def command(args, cwd=None, *, check=True):
    result = subprocess.run(args, cwd=cwd, text=True, capture_output=True)
    if check and result.returncode:
        raise WorkflowError(f"{' '.join(args)} failed:\n{result.stderr or result.stdout}")
    return result


def git(cwd, *args):
    return command(["git", *args], cwd).stdout.strip()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def say(message):
    print(message, flush=True)


# --- GitHub issue discovery -------------------------------------------------


def github_issue(repo, number):
    return json.loads(command([
        "gh", "issue", "view", str(number), "--repo", repo, "--json", ISSUE_FIELDS,
    ]).stdout)


def github_pages(endpoint, *, optional=False):
    result = command(["gh", "api", "--paginate", "--slurp", endpoint], check=False)
    if optional and result.returncode and re.search(r"HTTP (404|410)\b", result.stderr):
        return []
    if result.returncode:
        raise WorkflowError(f"Could not read {endpoint}: {result.stderr}")
    return [item for page in json.loads(result.stdout) for item in page]


def section(body, heading):
    match = re.search(rf"^##\s+{re.escape(heading)}\s*$\n(.*?)(?=^#{{1,2}}\s|\Z)",
                      body or "", re.M | re.S | re.I)
    return match.group(1).strip() if match else None


def references(text, repo):
    """Return (repository, issue number) pairs from GitHub links and #references."""
    pattern = r"https://github\.com/([\w.-]+/[\w.-]+)/issues/(\d+)|(?:([\w.-]+/[\w.-]+))?#(\d+)"
    return {(match[0] or match[2] or repo, int(match[1] or match[3]))
            for match in re.findall(pattern, text or "")}


def discover(repo, spec_number, include_closed):
    spec = github_issue(repo, spec_number)
    endpoint = f"repos/{repo}/issues/{spec_number}"
    children = github_pages(f"{endpoint}/sub_issues?per_page=100", optional=True)
    numbers = set()
    for child in children:
        child_repo = child["repository_url"].split("/repos/")[-1]
        if child_repo.lower() != repo.lower():
            raise WorkflowError(f"Cross-repository sub-issue {child['html_url']} is unsupported")
        numbers.add(child["number"])

    if not numbers:
        # The Markdown convention from /to-tickets and /wayfinder.
        body = spec["body"] or ""
        task_list = "\n".join(re.findall(r"^\s*[-*] \[[ xX]\]\s+.*$", body, re.M))
        for linked_repo, number in references(task_list, repo):
            if linked_repo.lower() == repo.lower():
                numbers.add(number)
        for issue in github_pages(f"repos/{repo}/issues?state=all&per_page=100"):
            if "pull_request" in issue or issue["number"] == spec_number:
                continue
            issue_body = issue.get("body") or ""
            parent = section(issue_body, "Parent") or ""
            parent += "\n" + "\n".join(re.findall(r"^Part of .*$", issue_body, re.M | re.I))
            if any(r.lower() == repo.lower() and n == spec_number
                   for r, n in references(parent, repo)):
                numbers.add(issue["number"])

    if not numbers or spec_number in numbers:
        raise WorkflowError("The spec needs linked sub-issues or explicit Parent/task-list references")

    tickets = []
    for number in sorted(numbers):
        issue = github_issue(repo, number)
        native = github_pages(f"repos/{repo}/issues/{number}/dependencies/blocked_by?per_page=100",
                              optional=True)
        blockers = {(item["repository_url"].split("/repos/")[-1], item["number"])
                    for item in native}
        body = issue["body"] or ""
        declared = section(body, "Blocked by")
        if declared is None:
            inline = re.search(r"^\s*(?:\*\*)?Blocked by(?::\*\*|\*\*:|:)\s*(.*)$", body, re.M | re.I)
            declared = inline.group(1) if inline else None
        if declared:
            text_blockers = references(declared, repo)
            if not text_blockers and not re.match(r"^\s*[-*]?\s*(?:none|no blockers|n/a)\b", declared, re.I):
                raise WorkflowError(f"Cannot parse blockers for #{number}: {declared}")
            blockers.update(text_blockers)
        skipped = issue["state"].upper() == "CLOSED" and not include_closed
        dependencies = set()
        for linked_repo, blocker in sorted(blockers):
            if linked_repo.lower() == repo.lower() and blocker in numbers:
                dependencies.add(blocker)
            elif not skipped:
                external = github_issue(linked_repo, blocker)
                if external["state"].upper() != "CLOSED":
                    raise WorkflowError(f"#{number} is blocked by open external issue {external['url']}")
        tickets.append({"issue": issue, "number": number, "depends_on": sorted(dependencies),
                        "status": "skipped" if skipped else "pending"})
    validate_graph(tickets)
    return spec, tickets


def frontier(tickets):
    done = {ticket["number"] for ticket in tickets if ticket["status"] in {"merged", "skipped"}}
    return sorted((ticket for ticket in tickets if ticket["status"] == "pending"
                   and set(ticket["depends_on"]) <= done), key=lambda ticket: ticket["number"])


def validate_graph(tickets):
    remaining = [dict(ticket) for ticket in tickets]
    while any(ticket["status"] == "pending" for ticket in remaining):
        available = frontier(remaining)
        if not available:
            raise WorkflowError("The ticket graph contains a cycle or unresolved dependency")
        for ticket in available:
            ticket["status"] = "merged"


def print_graph(spec, tickets):
    say(f"Spec #{spec['number']} — {spec['title']}")
    for ticket in tickets:
        blockers = ", ".join(f"#{n}" for n in ticket["depends_on"]) or "none"
        say(f"  #{ticket['number']} {ticket['issue']['title']} | blocked by: {blockers} | {ticket['status']}")


# --- Agent invocations and Git worktrees -----------------------------------


class Run:
    def __init__(self, directory, state):
        self.directory = directory
        self.state = state
        self.repo = Path(state["checkout"])
        self.integration = directory / "integration"
        self.branch = state["branch"]
        self.context = directory / "issues"
        self.logs = directory / "logs"
        self.logs.mkdir(exist_ok=True)

    def save(self):
        write_json(self.directory / "state.json", self.state)

    def log_command(self, args, cwd, label):
        log = self.logs / f"{label}-{uuid.uuid4().hex[:8]}.log"
        say(f"[{label}] {args[0]} → {log}")
        with log.open("w") as output:
            output.write(f"Command: {' '.join(args)}\n\n")
            output.flush()
            result = subprocess.run(args, cwd=cwd, stdout=output, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL)
        if result.returncode:
            raise WorkflowError(f"{label} failed (exit {result.returncode}); see {log}")
        return log

    def agent(self, role, cwd, prompt, *, read_only=False, schema=None):
        """Every call starts a separate, non-interactive Codex session."""
        identifier = f"{role}-{uuid.uuid4().hex[:8]}"
        result_file = self.logs / f"{identifier}.result"
        args = ["codex", "exec", "--sandbox", "read-only" if read_only else "workspace-write",
                "--ephemeral", "--no-subagents", "--color", "never",
                "--output-last-message", str(result_file)]
        if schema:
            schema_file = self.logs / f"{identifier}.schema.json"
            write_json(schema_file, schema)
            args += ["--output-schema", str(schema_file)]
        args += [f"""You are the {role} agent in a Python-managed spec implementation.
Work only on your assigned task. Read repository AGENTS.md and applicable skills.
The Python program owns Git branches, commits, scheduling and GitHub publication.
Do not push, close issues, create PRs, switch branches, or spawn other agents.
Frozen issue context: {self.context}
Shared exploration notes: {self.directory / 'codebase.md'}
Integration branch: {self.branch}

{prompt}"""]
        self.log_command(args, cwd, identifier)
        if not result_file.exists() or not result_file.read_text().strip():
            raise WorkflowError(f"{role} returned no report; see {self.logs}")
        return read_json(result_file) if schema else result_file.read_text()

    def ensure_worktree(self, path, branch, start):
        if not path.exists():
            exists = command(["git", "show-ref", "--verify", "--quiet", f"refs/heads/{branch}"],
                             self.repo, check=False).returncode == 0
            args = ["worktree", "add", str(path), branch] if exists else [
                "worktree", "add", "-b", branch, str(path), start]
            git(self.repo, *args)
        if git(path, "branch", "--show-current") != branch:
            raise WorkflowError(f"Unexpected branch at {path}; expected {branch}")

    def setup(self, cwd):
        # A separate node_modules directory avoids cross-worktree dependency/cache races.
        package_files = [cwd / name for name in ("package.json", "package-lock.json", ".npmrc")]
        fingerprint = hashlib.sha256(b"\0".join(p.read_bytes() for p in package_files if p.exists())).hexdigest()
        marker = self.directory / f"dependencies-{cwd.name}.txt"
        if not (cwd / "node_modules").is_dir() or not marker.exists() or marker.read_text() != fingerprint:
            self.log_command(["npm", "ci", "--prefer-offline"], cwd, f"setup-{cwd.name}")
            marker.write_text(fingerprint)

    def verify(self, cwd, label):
        self.setup(cwd)
        self.log_command(["npm", "run", "typecheck"], cwd, f"{label}-typecheck")
        self.log_command(["npm", "test"], cwd, f"{label}-tests")

    def commit(self, cwd, message, *, allow_empty=False):
        git(cwd, "add", "-A")
        git(cwd, "diff", "--cached", "--check")
        changed = command(["git", "diff", "--cached", "--quiet"], cwd, check=False).returncode
        if changed not in (0, 1):
            raise WorkflowError(f"Could not inspect staged changes in {cwd}")
        if changed or allow_empty:
            args = ["commit", "-m", message]
            if allow_empty:
                args.append("--allow-empty")
            git(cwd, *args)

    def job_path(self, job):
        return self.directory / job["name"]

    def prepare_job(self, job, name):
        if "branch" not in job:
            job.update(name=name, branch=f"{self.branch}-{name}", start=git(self.integration, "rev-parse", "HEAD"))
            self.save()
        self.ensure_worktree(self.job_path(job), job["branch"], job["start"])

    def implement(self, job, role, prompt):
        cwd = self.job_path(job)
        marker = self.directory / f"{job['name']}.implemented"
        if (marker.exists() and marker.read_text() == git(cwd, "rev-parse", "HEAD")
                and not git(cwd, "status", "--porcelain")):
            return
        self.setup(cwd)
        self.agent(role, cwd, prompt + "\nLeave your changes for Python to commit. Run relevant tests.")
        if git(cwd, "branch", "--show-current") != job["branch"]:
            raise WorkflowError(f"Agent changed branches in {cwd}")
        self.commit(cwd, f"Implement {job['name']}", allow_empty=True)
        marker.write_text(git(cwd, "rev-parse", "HEAD"))

    def is_merged(self, job):
        result = command(["git", "merge-base", "--is-ancestor", job["branch"], "HEAD"],
                         self.integration, check=False)
        if result.returncode not in (0, 1):
            raise WorkflowError(result.stderr)
        return result.returncode == 0

    def merging(self):
        return command(["git", "rev-parse", "--verify", "MERGE_HEAD"],
                       self.integration, check=False).returncode == 0

    def merge(self, job):
        """Only one merge may run at a time; dependencies unlock after verification."""
        job["status"] = "merging"
        self.save()
        if not self.is_merged(job) and not self.merging():
            if git(self.integration, "status", "--porcelain"):
                raise WorkflowError("Integration worktree has uncommitted changes before merge")
            result = command(["git", "merge", "--no-ff", "--no-edit", job["branch"]],
                             self.integration, check=False)
            if result.returncode and not self.merging():
                raise WorkflowError(f"Merge could not start: {result.stderr or result.stdout}")
        if self.merging():
            expected = git(self.integration, "rev-parse", job["branch"])
            if git(self.integration, "rev-parse", "MERGE_HEAD") != expected:
                raise WorkflowError("Integration worktree contains a merge for another branch")
            if git(self.integration, "diff", "--name-only", "--diff-filter=U"):
                self.agent("merger", self.integration, f"""Resolve the in-progress Git merge of {job['branch']}.
Preserve the intent of both tickets. Review conflict markers and tests. Leave the merge for Python to commit.""")
            if git(self.integration, "branch", "--show-current") != self.branch:
                raise WorkflowError("Merger changed the integration branch")
            if self.merging():
                git(self.integration, "add", "-A")
                git(self.integration, "diff", "--cached", "--check")
                git(self.integration, "commit", "--no-edit")
        if not self.is_merged(job):
            raise WorkflowError(f"Merge of {job['branch']} did not complete")
        # A resumed repair may have left uncommitted fixes. Verify those too.
        self.verify_and_repair(job)
        self.commit(self.integration, f"Repair integration of {job['name']}")
        job["status"] = "merged"
        job["merged_commit"] = git(self.integration, "rev-parse", "HEAD")
        self.save()
        say(f"Merged and verified {job['name']}")
        if self.state["publish"] and not self.state.get("pr"):
            self.publish_draft()

    def verify_and_repair(self, job):
        while True:
            try:
                self.verify(self.integration, job["name"])
                return
            except WorkflowError as error:
                if job.get("repairs", 0) >= 2:
                    raise WorkflowError(f"Repair limit reached for {job['name']}: {error}") from error
                job["repairs"] = job.get("repairs", 0) + 1
                self.save()
                self.agent("repair", self.integration, f"""Verification failed after integrating {job['branch']}.
{error}
Inspect the failure log, fix the root cause, and preserve the ticket's acceptance criteria.
Leave changes for Python to commit.""")
                if git(self.integration, "branch", "--show-current") != self.branch:
                    raise WorkflowError("Repair agent changed the integration branch")

    # --- Dynamic scheduler -------------------------------------------------

    def implement_tickets(self):
        tickets = self.state["tickets"]
        # Finish a merge interrupted by a failure or shutdown before taking another.
        for ticket in tickets:
            if ticket["status"] == "merging":
                self.merge(ticket)
            elif ticket["status"] == "running":
                ticket["status"] = "pending"
        self.save()
        if (self.state["publish"] and not self.state.get("pr")
                and any(ticket["status"] == "merged" for ticket in tickets)):
            self.publish_draft()
        running = {}
        failure = None
        with futures.ThreadPoolExecutor(max_workers=self.state["max_parallel"]) as pool:
            while True:
                if failure is None:
                    slots = self.state["max_parallel"] - len(running)
                    for ticket in frontier(tickets)[:slots]:
                        self.prepare_job(ticket, f"ticket-{ticket['number']}")
                        ticket["status"] = "running"
                        self.save()
                        prompt = f"""Implement ticket #{ticket['number']} in {self.context / f'issue-{ticket["number"]}.md'}.
Read the parent spec and shared notes. Apply the repo's tdd skill using the testing seams agreed in the spec.
Implement the ticket's acceptance criteria and respect work on other tickets in parallel.
Report any limitations or failures explicitly."""
                        future = pool.submit(self.implement, ticket, "implementer", prompt)
                        running[future] = ticket
                    implemented = sorted((t for t in tickets if t["status"] == "implemented"),
                                         key=lambda t: t["number"])
                    if implemented:
                        try:
                            self.merge(implemented[0])
                        except Exception as error:
                            failure = error
                        continue  # Recompute the frontier immediately after each merge.
                if not running:
                    if failure:
                        raise failure
                    if all(t["status"] in {"merged", "skipped"} for t in tickets):
                        return
                    raise WorkflowError("No runnable tickets remain")
                finished, _ = futures.wait(running, return_when=futures.FIRST_COMPLETED)
                for future in sorted(finished, key=lambda item: running[item]["number"]):
                    ticket = running.pop(future)
                    try:
                        future.result()
                        ticket["status"] = "implemented"
                    except Exception as error:
                        ticket["status"] = "pending"
                        failure = failure or error
                    self.save()

    # --- Two-axis review and optional QA -----------------------------------

    def review(self):
        if self.state.get("review_head") != git(self.integration, "rev-parse", "HEAD"):
            self.state["review_complete"] = False
            self.save()
        while not self.state.get("review_complete"):
            job = self.state.get("review_job")
            if job:
                if job["status"] != "merged":
                    self.prepare_job(job, job["name"])
                    if job["status"] == "pending":
                        self.implement(job, "review-fixes", f"""Address the findings in {job['reports']}.
Read both standards and spec reports. Correct valid findings and explain any that do not apply.""")
                        job["status"] = "implemented"
                        self.save()
                    self.merge(job)
                self.state.setdefault("review_jobs", []).append(job)
                self.state["review_job"] = None
                self.save()
                continue

            head = git(self.integration, "rev-parse", "HEAD")
            base = self.state["base"]
            if not git(self.integration, "diff", "--stat", base, head):
                raise WorkflowError("Integration contains no changes to review")
            reports = self.directory / f"review-{head[:12]}"
            reports.mkdir(exist_ok=True)
            briefs = {
                "standards": "Read AGENTS.md, CODING_STANDARDS.md and the code-review skill. Apply its standards and Fowler smell baseline. Cite files, lines, and relevant rules; distinguish hard violations and judgement calls. Report actionable findings only.",
                "spec": "Read the parent spec and all tickets and acceptance criteria. Report missing, partial, incorrect or out-of-scope behavior. Cite the relevant spec requirement and code location.",
            }
            with futures.ThreadPoolExecutor(max_workers=2) as pool:
                pending = {}
                for axis, brief in briefs.items():
                    path = reports / f"{axis}.json"
                    if not path.exists():
                        pending[axis] = pool.submit(self.agent, f"{axis}-review", self.integration,
                            f"Review the entire integration diff: git diff {base}..{head}.\n"
                            f"Commits: git log {base}..{head} --oneline.\n{brief}\n"
                            "Return an empty findings list only if there are no actionable issues.",
                            read_only=True, schema=REVIEW_SCHEMA)
                for axis, future in pending.items():
                    write_json(reports / f"{axis}.json", future.result())
            review_reports = [read_json(reports / f"{axis}.json") for axis in briefs]
            say(f"Review {head[:12]}: {len(review_reports[0]['findings'])} standards and "
                f"{len(review_reports[1]['findings'])} spec findings")
            if not any(report["findings"] for report in review_reports):
                self.state["review_complete"] = True
                self.state["review_head"] = head
                self.save()
                return
            count = len(self.state.get("review_jobs", []))
            if count >= 2:
                raise WorkflowError(f"Review-fix limit reached; outstanding findings in {reports}")
            self.state["review_job"] = {"name": f"review-fixes-{count + 1}", "status": "pending",
                                        "reports": str(reports)}
            self.save()

    def qa(self):
        if not self.state["qa"]:
            return
        head = git(self.integration, "rev-parse", "HEAD")
        if self.state.get("qa_complete") and self.state.get("qa_head") == head:
            return
        name = f"qa-{head[:12]}"
        jobs = self.state.setdefault("qa_jobs", {})
        job = jobs.setdefault(name, {"name": name, "status": "pending"})
        self.prepare_job(job, name)
        cwd = self.job_path(job)
        self.setup(cwd)
        report = self.agent("qa", cwd, """Exercise the complete feature against the spec in this isolated worktree.
If appropriate, seed the local database with npm run db:seed, start the app and use available browser or HTTP tools.
Verify actual user flows and report what you observed. Return passed=false if blocked or if any requirement fails.
Do not edit tracked files. Stop any dev server you start.""", schema=QA_SCHEMA)
        write_json(self.directory / "qa.json", report)
        if not report["passed"] or git(cwd, "status", "--porcelain"):
            raise WorkflowError(f"QA failed or modified source; see {self.directory / 'qa.json'}")
        self.state["qa_complete"] = True
        self.state["qa_head"] = head
        self.save()

    # --- Optional GitHub publication ---------------------------------------

    def origin_repo(self):
        url = git(self.repo, "remote", "get-url", "origin")
        match = re.search(r"github\.com[:/]([^/]+/[^/]+?)(?:\.git)?$", url)
        if not match:
            raise WorkflowError("--publish requires a GitHub origin remote")
        return match.group(1)

    def pr_body(self, final=False):
        spec = self.state["spec"]
        lines = [f"Implements {spec['title']}.", "", f"Closes #{spec['number']}"]
        lines.extend(f"Closes #{ticket['number']}" for ticket in self.state["tickets"])
        if final:
            lines += ["", "## Verification", "- Full test suite and typecheck passed.",
                      "- Standards and spec reviews passed."]
            if self.state["qa"]:
                lines.append("- QA passed.")
        body = self.directory / "pr-body.md"
        body.write_text("\n".join(lines) + "\n")
        return body

    def publish_draft(self):
        repo = self.state["github_repo"]
        origin_owner = self.origin_repo().split("/")[0]
        git(self.integration, "push", "origin", self.branch)
        existing = json.loads(command(["gh", "pr", "list", "--repo", repo, "--state", "all",
            "--head", self.branch, "--json", "url,headRepositoryOwner,state"]).stdout)
        matches = [pr for pr in existing if pr["headRepositoryOwner"] and
                   pr["headRepositoryOwner"]["login"].lower() == origin_owner.lower()]
        if matches:
            if matches[0]["state"] != "OPEN":
                raise WorkflowError(f"Existing PR is {matches[0]['state']}: {matches[0]['url']}")
            url = matches[0]["url"]
        else:
            base = json.loads(command(["gh", "repo", "view", repo, "--json", "defaultBranchRef"]).stdout)["defaultBranchRef"]["name"]
            head = self.branch if self.origin_repo().lower() == repo.lower() else f"{origin_owner}:{self.branch}"
            url = command(["gh", "pr", "create", "--repo", repo, "--draft", "--base", base,
                           "--head", head, "--title", self.state["spec"]["title"],
                           "--body-file", str(self.pr_body())], cwd=self.integration).stdout.strip()
        self.state["pr"] = url
        self.save()
        say(f"Draft PR: {url}")

    def finish_pr(self):
        if not self.state["publish"]:
            return
        if not self.state.get("pr"):
            self.publish_draft()
        url = self.state["pr"]
        git(self.integration, "push", "origin", self.branch)
        command(["gh", "pr", "edit", url, "--body-file", str(self.pr_body(final=True))])
        pr = json.loads(command(["gh", "pr", "view", url, "--json", "comments,isDraft,state"]).stdout)
        if pr["state"] != "OPEN":
            raise WorkflowError(f"PR is {pr['state']}: {url}")
        marker = "<!-- implement-spec review reports -->"
        if not any(marker in comment["body"] for comment in pr["comments"]):
            reports = [marker, "## Review reports"]
            for folder in sorted(self.directory.glob("review-*")):
                if folder.is_dir() and re.fullmatch(r"review-[0-9a-f]{12}", folder.name):
                    for axis in ("standards", "spec"):
                        report = read_json(folder / f"{axis}.json")
                        reports += [f"\n### {folder.name} — {axis}", report["summary"]]
                        reports.extend(f"- **{f['title']}** — {f['detail']}" for f in report["findings"])
            body = self.directory / "pr-review.md"
            body.write_text("\n".join(reports) + "\n")
            command(["gh", "pr", "comment", url, "--body-file", str(body)])
        if pr["isDraft"]:
            command(["gh", "pr", "ready", url])
        say(f"Pull request ready: {url}")

    def cleanup(self):
        jobs = self.state["tickets"] + self.state.get("review_jobs", [])
        jobs += list(self.state.get("qa_jobs", {}).values())
        for job in jobs:
            if "name" not in job:
                continue
            path = self.job_path(job)
            if path.exists():
                if git(path, "branch", "--show-current") != job["branch"] or git(path, "status", "--porcelain"):
                    raise WorkflowError(f"Preserving changed worktree {path}; clean it before resuming cleanup")
                # Remove only our clean worktree, including ignored node_modules/build artifacts.
                git(self.repo, "worktree", "remove", "--force", str(path))

    def execute(self):
        if self.state.get("complete"):
            say(f"Already complete: {self.branch}")
            return
        self.context.mkdir(exist_ok=True)
        for issue in [self.state["spec"]] + [ticket["issue"] for ticket in self.state["tickets"]]:
            path = self.context / f"issue-{issue['number']}.md"
            if not path.exists():
                path.write_text(issue_markdown(issue))
        if self.state["publish"]:
            self.origin_repo()
        self.ensure_worktree(self.integration, self.branch, self.state["base"])
        if not self.state.get("baseline_verified"):
            self.verify(self.integration, "baseline")
            self.state["baseline_verified"] = True
            self.save()
        notes = self.directory / "codebase.md"
        if not notes.exists():
            notes.write_text(self.agent("exploration", self.integration, """Explore the codebase for all tickets in the spec.
Return Markdown with exact file paths, lines, existing components/services, schema, tests,
conventions, potential overlap between tickets, and pitfalls. Avoid implementing anything.
Treat the current checkout as the source of truth; do not copy previous implementations from history.""", read_only=True))
        self.implement_tickets()
        if self.state["publish"] and not self.state.get("pr"):
            self.publish_draft()
        reviewing_merge = (self.state.get("review_job") or {}).get("status") == "merging"
        if not reviewing_merge and git(self.integration, "status", "--porcelain"):
            raise WorkflowError("Commit or resolve changes in the integration worktree before review")
        self.review()
        self.verify(self.integration, "final")
        if git(self.integration, "status", "--porcelain"):
            raise WorkflowError("Final verification modified the integration worktree")
        self.qa()
        self.finish_pr()
        self.cleanup()
        self.state["complete"] = True
        self.save()
        say(f"Complete: {self.branch}\nIntegration worktree: {self.integration}\nReports: {self.directory}")


# --- CLI and persistent run state ------------------------------------------


def issue_markdown(issue):
    comments = "\n\n".join(f"### {(comment.get('author') or {}).get('login', 'unknown')}\n{comment['body']}"
                             for comment in issue.get("comments", []))
    return f"# #{issue['number']} — {issue['title']}\n\n{issue['url']}\n\n{issue['body'] or ''}\n\n## Comments\n\n{comments}\n"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("spec", nargs="?", help="GitHub issue number, e.g. 4 or '#4'")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="Issue repository (OWNER/REPO)")
    parser.add_argument("--max-parallel", type=int, default=2)
    parser.add_argument("--include-closed", action="store_true", help="Reimplement closed child tickets")
    parser.add_argument("--plan", action="store_true", help="Read and validate the graph without running agents")
    parser.add_argument("--qa", action="store_true", help="Run a final application QA agent")
    parser.add_argument("--publish", action="store_true", help="Push to origin and create/update a GitHub draft PR")
    parser.add_argument("--run-dir", type=Path, help="New directory outside the clone for state and worktrees")
    parser.add_argument("--resume", type=Path, help="Resume using the saved configuration and issue snapshot")
    args = parser.parse_args()
    if bool(args.spec) == bool(args.resume):
        parser.error("provide either a spec number or --resume")
    if args.resume and (args.plan or args.run_dir):
        parser.error("--resume uses the existing run directory and configuration")
    if args.max_parallel < 1:
        parser.error("--max-parallel must be positive")
    if args.spec and not re.fullmatch(r"#?[1-9]\d*", args.spec):
        parser.error("spec must be a positive GitHub issue number")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", args.repo):
        parser.error("--repo must be OWNER/REPO")
    return args


def main():
    args = arguments()
    if args.resume:
        directory = args.resume.expanduser().resolve()
    else:
        spec, tickets = discover(args.repo, int(args.spec.lstrip("#")), args.include_closed)
        print_graph(spec, tickets)
        if args.plan:
            return
        if all(ticket["status"] == "skipped" for ticket in tickets):
            say("All child tickets are closed. Use --include-closed to replay them.")
            return
        checkout = Path(git(Path.cwd(), "rev-parse", "--show-toplevel")).resolve()
        suffix = uuid.uuid4().hex[:8]
        slug = re.sub(r"[^a-z0-9]+", "-", spec["title"].lower()).strip("-")[:45]
        branch = f"spec-{spec['number']}-{slug}-{suffix}"
        directory = (args.run_dir or Path.home() / ".local/state/implement-spec" / branch).expanduser().resolve()
        if directory == checkout or checkout in directory.parents:
            raise WorkflowError("Choose a run directory outside the source checkout")
        directory.mkdir(parents=True, exist_ok=False)
        state = {"checkout": str(checkout), "github_repo": args.repo, "spec": spec, "tickets": tickets,
                 "base": git(checkout, "rev-parse", "HEAD"), "branch": branch,
                 "max_parallel": args.max_parallel, "publish": args.publish, "qa": args.qa}
        write_json(directory / "state.json", state)
    say(f"Run directory: {directory}\nResume: python3 scripts/implement_spec.py --resume {str(directory)!r}")
    with (directory / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise WorkflowError("This run is already active") from error
        run = Run(directory, read_json(directory / "state.json"))
        run.execute()


if __name__ == "__main__":
    try:
        main()
    except (WorkflowError, OSError, ValueError, KeyboardInterrupt) as error:
        say(f"Stopped: {error or 'interrupted'}. Existing run data and worktrees are preserved.")
        sys.exit(1)
