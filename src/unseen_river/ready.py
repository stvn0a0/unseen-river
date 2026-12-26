"""What has to be so before the final test starts or goes on.

check_ready() makes every check, and tries every model on one practice photo. It
writes nothing in the project and never opens the final-test guard. Whatever is
wrong, it raises NotReady with the reason.
"""

import contextlib
import dataclasses
import itertools
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path

from unseen_river import baselines, captions, final, freeze, lock, rehearsal, shortcuts, store

FIXES = "rules/fixes.json"  # for each commit whose code stopped a run, the reason for the fix
# What STARTED.txt says of a version of the code. The freeze tells versions apart: it covers all code, fits, rules, data
# and packages. The commit is where the version was first run; later ones with the same freeze change nothing in the test.
VERSION = ("commit", "freeze")


class NotReady(Exception):
    """The final test can't start, or can't go on."""


@contextlib.contextmanager
def refusing(what: str) -> Iterator[None]:
    """Turn any failure into NotReady that says what was being done."""
    try:
        yield
    except NotReady:
        raise
    except lock.LockBroken as error:
        raise NotReady(str(error)) from error
    except Exception as error:
        why = f"{error.filename} is missing" if isinstance(error, FileNotFoundError) and error.filename else error
        raise NotReady(f"{what}: {type(error).__name__}: {why}") from error


@dataclasses.dataclass
class Start:
    """A run that may start or go on."""

    versions: list[dict[str, str]]  # each version of the code so far, the current one last
    new: bool  # whether STARTED.txt doesn't name the current one yet
    fixes: list[dict]  # one for each version after the first, see _fix()
    frozen: final.Frozen
    cameras: dict  # FREEZE.json's


# The run so far

def started_text(start: Start, time: str) -> str:
    """What to add to STARTED.txt for the current version of the code."""
    first = len(start.versions) == 1
    lines = [f"{'started' if first else 'fixed'} {time}", *(f"{key} {start.versions[-1][key]}" for key in VERSION)]
    if not first:
        lines.append(f"finished {' '.join(start.fixes[-1]['finished']) or 'none'}")
    return "\n".join(lines) + "\n"


def read_started() -> tuple[list[dict[str, str]], list[list[str]]]:
    """The versions in STARTED.txt, and for each one after the first the steps that were finished at that fix."""
    lines = (final.final_folder() / final.STARTED).read_text(encoding="utf-8").splitlines()
    pairs = [line.split(" ", 1) for line in lines]
    blocks = [dict(pair for pair in block if len(pair) == 2)
              for block in [pairs[:3], *(pairs[n:n + 4] for n in range(3, len(pairs), 4))]]
    if any(list(block) != (["fixed", *VERSION, "finished"] if n else ["started", *VERSION])
           for n, block in enumerate(blocks)):
        raise NotReady(f"results/final/{final.STARTED} can't be read")
    finished = [[] if block["finished"] == "none" else block["finished"].split() for block in blocks[1:]]
    return [{key: block[key] for key in VERSION} for block in blocks], finished


def finished_steps() -> list[str]:
    """The steps that the run has saved so far."""
    return [step for step in final.STEPS
            if step != final.UNREADABLE and final.step_file(final.final_folder(), step).exists()]


def check_unfinished() -> None:
    """Raise NotReady unless there is a run that was started and has no result."""
    if not (final.final_folder() / final.STARTED).exists():
        raise NotReady(f"results/final/{final.STARTED} is missing, so there is no run to go on with")
    if (final.final_folder() / final.PAGE).exists():
        raise NotReady("the final test has finished, and it runs once")


def _check_not_started() -> None:
    folder = final.final_folder()
    if (folder / final.PAGE).exists():
        raise NotReady("the final test has finished, and it runs once")
    if (folder / final.STARTED).exists():
        raise NotReady(f"results/final/{final.STARTED} exists: the final test was started already, and it runs once. "
                       "It can only go on, with --resume")
    # A half-written STARTED.txt means that nothing was started: the guard opens only after it is whole.
    if folder.exists() and any(path.name != f"{final.STARTED}.part" for path in folder.iterdir()):
        raise NotReady("results/final holds files, though no run was started")


# Git

def git(*command: str) -> str:
    done = subprocess.run(["git", "-C", str(store.ROOT), *command], capture_output=True, text=True, encoding="utf-8")
    if done.returncode:
        raise NotReady(f"git {command[0]} failed: {done.stderr.strip()}")
    return done.stdout


def _check_committed(resuming: bool) -> None:
    """Everything but ignored files is committed, except what the run being resumed wrote itself."""
    written = (final.STARTED, final.DETAILS, final.PAGE, *(f"steps/{step}.json" for step in final.STEPS))
    own = {f"results/final/{final.STARTED}.part"}
    if resuming:
        own |= {f"results/final/{name}{part}" for name in written for part in ("", ".part")}
    changed = [line for line in git("status", "--porcelain", "--untracked-files=all").splitlines()
               if line[3:] not in own]
    if changed:
        raise NotReady(f"the working tree has changes that are not committed: {', '.join(changed)}")
    needed = [freeze.FREEZE_FILE, *(name for name in freeze.names(store.ROOT) if not name.startswith("data/"))]
    if (store.ROOT / FIXES).exists():
        needed.append(FIXES)
    absent = set(needed) - set(git("ls-files").splitlines())
    if absent:
        raise NotReady(f"{', '.join(sorted(absent))} is not committed")


# Going on with other code

def fix_reason(stopped: str) -> str:
    """The reason in rules/fixes.json for fixing the code of this commit."""
    with refusing(FIXES):
        notes = store.read_json(store.ROOT / FIXES, {})
        reason = notes.get(stopped)
        if not (isinstance(reason, str) and reason.strip()):
            raise NotReady(f"the run was started with commit {stopped}. To go on with other code, {FIXES} must hold the "
                           f'reason: {{"{stopped}": "what the bug was and what was changed"}}. See rules/RULES.md')
    return reason.strip()


def _was_committed(names: list[str]) -> bool:
    """Whether any of these files is or ever was in git. --reflog also finds a commit that was taken back."""
    return bool(git("ls-files", "--", *names).strip()
                or git("log", "-1", "--format=%H", "--full-history", "--all", "--reflog", "--", *names).strip())


def check_no_result() -> None:
    """Raise NotReady if the run has given a result, even one that was deleted since. Then no other code may go on."""
    names = [f"results/final/{name}" for name in (final.DETAILS, final.PAGE)]
    found = [name + part for name in names for part in ("", ".part") if (store.ROOT / (name + part)).exists()]
    if not found and _was_committed(names):
        found = ["it is in git"]
    if found:
        raise NotReady(f"there is a result ({', '.join(found)}), so the run can't go on with other code. Only the "
                       "code that wrote it may finish the page")


def _files_changed(before: str, now: str) -> list[str]:
    """The files that differ between two FREEZE.txt texts."""
    before, now = lock.parse(before), lock.parse(now)
    return [name for name in sorted(before.keys() | now.keys()) if before.get(name) != now.get(name)]


def _listing_at(commit: str) -> str:
    return git("show", f"{commit}:{freeze.FREEZE_FILE}")


def check_only_code_changed(stopped: dict[str, str], listing: str) -> None:
    """Raise NotReady unless this FREEZE.txt differs from that of the version that stopped in code files only."""
    other = [name for name in _files_changed(_listing_at(stopped["commit"]), listing) if not freeze.is_code(name)]
    if other:
        raise NotReady(f"only code may change while the final test is stopped, but these did too: {', '.join(other)}")


def check_rehearsed() -> None:
    """Raise NotReady unless a fresh rehearsal has passed with the files, software and models in use now."""
    passed = store.read_json(rehearsal.folder(fresh=True) / rehearsal.PASSED, None)
    if passed != freeze.used(store.ROOT):
        raise NotReady("no fresh rehearsal has passed with these very files. "
                       "Run scripts/07_final_test.py --rehearse-fresh first")


def _fix(before: dict[str, str], after: dict[str, str], finished: list[str]) -> dict:
    """What the result says about going from one version of the code to the next."""
    stopped, fixed = before["commit"], after["commit"]
    return dict(stopped=stopped, fixed=fixed, reason=fix_reason(stopped),
                files=_files_changed(_listing_at(stopped), _listing_at(fixed)), finished=finished)


def _versions(resuming: bool) -> tuple[list[dict[str, str]], bool, list[dict]]:
    """Start's versions, new and fixes."""
    now = dict(commit=git("rev-parse", "HEAD").strip(), freeze=lock.checksum(store.ROOT / freeze.FREEZE_FILE))
    if not resuming:
        return [now], True, []
    versions, finished = read_started()
    new = versions[-1]["freeze"] != now["freeze"]
    if new:
        check_no_result()
        fix_reason(versions[-1]["commit"])
        check_only_code_changed(versions[-1], (store.ROOT / freeze.FREEZE_FILE).read_text(encoding="utf-8"))
        check_rehearsed()
        versions.append(now)
        finished.append(finished_steps())
    elif versions[-1]["commit"] != now["commit"] and _was_committed([f"results/final/{final.PAGE}"]):
        raise NotReady("the final test has finished, and it runs once")  # though its page was deleted since
    return versions, new, [_fix(before, after, steps)
                           for (before, after), steps in zip(itertools.pairwise(versions), finished, strict=True)]


# Photos and data

def check_photos(group: str) -> None:
    """Raise NotReady unless every photo of the group is downloaded or recorded as bad. Reads no level."""
    with refusing("the list of photos can't be read"):
        bad = store.bad_photos()
        missing = [f"{cam_id}/{name}" for cam_id, names in store.download_list(group).items() for name in names
                   if name not in bad.get(cam_id, {}) and not store.photo_path(cam_id, name, masked=False).exists()]
    if missing:
        raise NotReady(f"{len(missing)} {group} photo{' is' if len(missing) == 1 else 's are'} neither downloaded nor "
                       f"recorded as bad ({', '.join(missing[:freeze.SHOWN])}): run scripts/04_photos.py download")


def _check_no_early_look() -> None:
    """Raise NotReady if anything was made from a final photo already: the run would take it for its own."""
    final_cams = set(store.read_object(store.SPLIT, "final")["final"])
    for folder in ("photos/masked", "cache", "rehearsal"):
        for path in (store.DATA / folder).rglob("*"):
            if path.name.removesuffix(".part").removesuffix(".npz") in final_cams:
                raise NotReady(f"{path.relative_to(store.ROOT).as_posix()} was made from a final camera's photos before "
                               "the final test. Find out how, and delete it only if nobody has used it")


def check_data(cameras_file: dict) -> None:
    """Raise NotReady unless the software, the models and the final cameras' data are the frozen ones."""
    with refusing("the final cameras' data can't be checked"):
        found = freeze.changes(cameras_file, final.unreadable(final.final_folder()))
    if found:
        raise NotReady("; ".join(found))


# The models

def try_models(frozen: final.Frozen) -> None:
    """Run the text detector and every model on one practice photo, with nothing taken from a cache.

    They all stay loaded together, as they do in the run.
    """
    cam = next(cam for cam in store.records("practice") if cam.names)
    cam = dataclasses.replace(cam, times=cam.times[:1], names=cam.names[:1], levels=cam.levels[:1])
    with tempfile.TemporaryDirectory() as folder, store.derived_in(Path(folder)):
        captions.cover_photo(cam.cam_id, cam.names[0])
        for method in frozen.methods.values():
            final.predict(method, [cam])
        shortcuts.check_cameras(frozen.methods[frozen.decision["ships"]], [cam])  # the snow flag's text half too


def check_project(resuming: bool) -> tuple[list[dict[str, str]], bool, list[dict]]:
    """The checks that load no model and read no photo: the run so far, the project's files and git.

    Returns Start's versions, new and fixes.
    """
    if resuming:
        check_unfinished()
    else:
        _check_not_started()
    with refusing("the lock and the freeze can't be checked"):
        lock.check(store.ROOT)
        freeze.check_files(store.ROOT)
    _check_committed(resuming)
    with refusing(f"results/final/{final.STARTED} and the freeze can't be compared"):
        return _versions(resuming)


def check_ready(resuming: bool) -> Start:
    """Every check, the quick ones first."""
    versions, new, fixes = check_project(resuming)
    with refusing("the covered photos can't be used"):
        captions.check_version()
    with refusing("the graphics card can't be used"):
        baselines.check_card()
    if not resuming:
        check_photos("final")
        with refusing("covered photos and caches can't be checked"):
            _check_no_early_look()
    with refusing(f"{freeze.STATE_FILE} can't be read"):
        state = store.read_object(store.ROOT / freeze.STATE_FILE, "versions", "models", "cameras")
    check_data(state)
    with refusing("the frozen methods can't be loaded"):
        frozen = final.load_frozen()
    with refusing("the models don't all work"):
        try_models(frozen)
    return Start(versions, new, fixes, frozen, state["cameras"])
