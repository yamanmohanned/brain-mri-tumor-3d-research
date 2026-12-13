"""Synapse access for BraTS 2023: secure token handling, discovery of the training archive and a resumable, verified download.

Design points (each is covered by tests/test_colab_support.py with a fake backend; the live Synapse calls themselves cannot be tested offline):

* The personal access token is read at run time from Colab Secrets (``google.colab.userdata``) or the environment, handed straight to
  ``Synapse.login(authToken=...)`` and never printed, logged, stored in a file, or left in an exception message (see ``redact``).
* Only the NON-deprecated client API is used: ``synapseclient.operations.get`` + ``FileOptions`` and ``Project/Folder.walk``.
  (``Synapse.get`` has been deprecated since 4.11.0 and ``Synapse.getChildren`` since 4.9.0; both are scheduled for removal in 5.0.0.)
* A file that already exists on Drive is never downloaded again: it is accepted if its size, mtime and md5 match the verification record,
  or - when no record exists - if a full md5 of the existing file equals the md5 Synapse reports.
* Transient failures are retried with exponential backoff; authentication and access-restriction errors are NOT retried and are turned
  into an explanation of what the user has to do (Synapse terms / data-access request cannot be bypassed from code).
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional, Protocol

from .paths import atomic_write_json, read_json, utc_now

BRATS2023_PROJECT_ID = "syn51156910"      # "BraTS 2023 Challenge" Synapse project (the training data are inside it; see discover())
# The adult-glioma training archive is documented as ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip; the pattern is deliberately a bit looser.
DEFAULT_ARCHIVE_REGEX = r"(?i)^(?=.*gli)(?=.*train)(?!.*(valid|post|mask)).*\.zip$"
SYNAPSE_DOWNLOAD_HELP = (
    "Synapse refused the download. This is NOT a code problem: the BraTS 2023 data need (1) a Synapse account, (2) the BraTS data-access "
    "request/approval (https://www.synapse.org/brats2023 -> 'Data' / data-access form) and (3) acceptance of the access terms on the "
    "project page while logged in as the user who owns the token. Approval is granted by the BraTS organisers, not by this notebook.")


class SecretError(RuntimeError):
    """A required secret is missing or not readable (message never contains the secret)."""


class SynapseAuthError(RuntimeError):
    """Token missing/invalid/expired."""


class SynapseAccessError(RuntimeError):
    """Authenticated, but no permission / unmet access requirements."""


class DownloadError(RuntimeError):
    """Download or verification failed after retries."""


# --------------------------------------------------------------------------------------------- secrets

def get_secret(name: str, required: bool = True) -> Optional[str]:
    """Read a secret from Colab Secrets (preferred) or an environment variable. NEVER print the return value."""
    value = None
    try:
        from google.colab import userdata  # only exists inside Colab
    except ImportError:
        userdata = None
    if userdata is not None:
        try:
            value = userdata.get(name)
        except Exception as exc:  # SecretNotFoundError / NotebookAccessError / TimeoutException
            kind = type(exc).__name__
            if kind == "NotebookAccessError":
                raise SecretError(f"Secret '{name}' exists but 'Notebook access' is switched OFF for this notebook "
                                  "(Colab left sidebar > key icon > toggle the switch next to the secret).") from None
            if kind != "SecretNotFoundError":
                raise SecretError(f"Could not read secret '{name}' ({kind}).") from None
    value = value or os.environ.get(name)
    if required and not value:
        raise SecretError(f"Secret '{name}' not found. Add it in Colab (left sidebar > key icon > Add new secret), name it exactly '{name}', "
                          "paste the token as the value and enable 'Notebook access'.")
    return value or None


def redact(text: object, secrets: Iterable[Optional[str]] = ()) -> str:
    """Remove secret values (and anything that looks like a bearer token) from text that may be printed or logged."""
    s = str(text)
    for sec in secrets:
        if sec and len(sec) >= 6:
            s = s.replace(sec, "***")
    s = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{12,}", r"\1***", s)
    s = re.sub(r"(?i)(authtoken['\"=: ]+)[A-Za-z0-9._\-]{12,}", r"\1***", s)
    s = re.sub(r"gh[pousr]_[A-Za-z0-9]{20,}", "***", s)
    s = re.sub(r"github_pat_[A-Za-z0-9_]{20,}", "***", s)
    return s


# --------------------------------------------------------------------------------------------- backend

@dataclass(frozen=True)
class RemoteFile:
    id: str
    name: str
    size: Optional[int]
    md5: Optional[str]
    folder: str = ""


class SynapseBackend(Protocol):
    def login(self, token: str) -> str: ...
    def walk(self, root_id: str) -> Iterable[dict]: ...
    def file_info(self, entity_id: str) -> RemoteFile: ...
    def download(self, entity_id: str, dest_dir: Path) -> Path: ...


class RealSynapseBackend:
    """Thin adapter over ``synapseclient`` >= 4.11 (OOP models + ``operations.get``)."""

    def __init__(self, cache_dir: Optional[str] = None, secrets: Iterable[Optional[str]] = ()):
        self.cache_dir = cache_dir
        self._secrets = list(secrets)
        self.syn = None

    @property
    def secrets(self) -> list:
        """Values to scrub from any text that is printed or logged (the downloader shares this list)."""
        return self._secrets

    # -- error translation (never leaks the token, drops the original traceback chain)
    def _translate(self, exc: Exception) -> Exception:
        from synapseclient.core import exceptions as sx
        status = getattr(getattr(exc, "response", None), "status_code", None)
        msg = redact(str(exc), self._secrets)[:400]
        if isinstance(exc, (sx.SynapseNoCredentialsError, sx.SynapseAuthenticationError)) or status == 401:
            return SynapseAuthError("Synapse rejected the token (missing, expired, wrong scope or revoked). Create a new personal access token at "
                                    "https://www.synapse.org/#!PersonalAccessTokens: with 'View' and 'Download' permissions, update the Colab secret, re-run.")
        if isinstance(exc, sx.SynapseUnmetAccessRestrictions) or status == 403:
            return SynapseAccessError(f"{SYNAPSE_DOWNLOAD_HELP} Details: {msg}")
        if isinstance(exc, sx.SynapseNotFoundError) or status == 404:
            return FileNotFoundError(f"Synapse entity not found or not visible to this account: {msg}")
        return RuntimeError(msg)

    def login(self, token: str) -> str:
        try:
            import synapseclient
        except ImportError as exc:  # pragma: no cover - environment problem
            raise RuntimeError("synapseclient is not installed (pip install 'synapseclient>=4.11,<5')") from exc
        self._secrets.append(token)
        try:
            kw = {"cache_root_dir": self.cache_dir} if self.cache_dir else {}
            self.syn = synapseclient.Synapse(silent=True, **kw)
            self.syn.login(authToken=token, silent=True)
        except Exception as exc:
            raise self._translate(exc) from None
        return str(getattr(self.syn, "username", None) or "authenticated")

    def walk(self, root_id: str) -> Iterable[dict]:
        from synapseclient.operations import get
        try:
            root = get(synapse_id=root_id, synapse_client=self.syn)
            kind = type(root).__name__
            if kind == "File":
                yield {"id": root.id, "name": root.name, "type": "file", "folder": ""}
                return
            if kind not in ("Project", "Folder"):
                raise RuntimeError(f"{root_id} is a {kind}; expected a Project, Folder or File")
            for (dirpath, _dir_id), _folders, files in root.walk(include_types=["folder", "file"], recursive=True, synapse_client=self.syn):
                for f in files:
                    yield {"id": f.id, "name": f.name, "type": "file", "folder": dirpath}
        except Exception as exc:
            raise self._translate(exc) from None

    def file_info(self, entity_id: str) -> RemoteFile:
        from synapseclient.operations import FileOptions, get
        try:
            f = get(synapse_id=entity_id, file_options=FileOptions(download_file=False), synapse_client=self.syn)
        except Exception as exc:
            raise self._translate(exc) from None
        fh = getattr(f, "file_handle", None)
        size = getattr(f, "content_size", None) or getattr(fh, "content_size", None)
        md5 = getattr(f, "content_md5", None) or getattr(fh, "content_md5", None)
        return RemoteFile(id=f.id, name=f.name, size=int(size) if size else None, md5=md5)

    def download(self, entity_id: str, dest_dir: Path) -> Path:
        from synapseclient.operations import FileOptions, get
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        try:
            f = get(synapse_id=entity_id, file_options=FileOptions(download_file=True, download_location=str(dest_dir), if_collision="overwrite.local"),
                    synapse_client=self.syn)
        except Exception as exc:
            raise self._translate(exc) from None
        if not getattr(f, "path", None):
            raise RuntimeError(f"Synapse returned no local path for {entity_id}")
        return Path(f.path)


# --------------------------------------------------------------------------------------------- downloader

def md5_file(path: str | Path, chunk: int = 1 << 23, progress: Optional[Callable[[int, int], None]] = None) -> str:
    h = hashlib.md5()
    total = Path(path).stat().st_size
    done = 0
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
            done += len(block)
            if progress:
                progress(done, total)
    return h.hexdigest()


def local_verified_archives(raw_dir: str | Path, record_path: str | Path) -> list[str]:
    """Names of archives in ``raw_dir`` that match their verification record (size + mtime): usable without logging in to Synapse again."""
    rec = read_json(record_path, {}) or {}
    out = []
    for name, r in rec.get("files", {}).items():
        p = Path(raw_dir) / name
        if p.is_file() and p.stat().st_size == r.get("size") and p.stat().st_mtime_ns == r.get("mtime_ns"):
            out.append(name)
    return out


class SynapseDownloader:
    def __init__(self, backend: SynapseBackend, raw_dir: str | Path, record_path: str | Path, *, log: Callable[[str], None] = print,
                 max_retries: int = 5, backoff_s: float = 5.0, sleep: Callable[[float], None] = time.sleep, secrets: Iterable[Optional[str]] = ()):
        self.backend, self.raw_dir, self.record_path = backend, Path(raw_dir), Path(record_path)
        self.log, self.max_retries, self.backoff_s, self.sleep = log, max_retries, backoff_s, sleep
        self._secrets = list(secrets)

    # ---- records
    def _records(self) -> dict:
        return read_json(self.record_path, {"schema": 1, "files": {}}) or {"schema": 1, "files": {}}

    def _save_record(self, remote: RemoteFile, path: Path, md5: str) -> dict:
        st = path.stat()
        rec = self._records()
        rec.setdefault("files", {})[remote.name] = {"entity_id": remote.id, "size": st.st_size, "mtime_ns": st.st_mtime_ns, "md5": md5, "remote_md5": remote.md5,
                                                    "remote_size": remote.size, "verified_utc": utc_now(), "path": str(path)}
        atomic_write_json(self.record_path, rec)
        return rec["files"][remote.name]

    # ---- discovery
    def discover(self, root_id: str, pattern: str = DEFAULT_ARCHIVE_REGEX) -> list[RemoteFile]:
        """Walk the Synapse project/folder and return the files whose NAME matches ``pattern`` (with size + md5 from Synapse)."""
        rx = re.compile(pattern)
        found = []
        for entry in self.backend.walk(root_id):
            if entry.get("type") == "file" and rx.search(entry["name"]):
                info = self.backend.file_info(entry["id"])
                found.append(RemoteFile(info.id, info.name, info.size, info.md5, entry.get("folder", "")))
        return found

    @staticmethod
    def choose(candidates: list[RemoteFile], entity_id: Optional[str] = None) -> RemoteFile:
        if entity_id:
            m = [c for c in candidates if c.id == entity_id]
            if m:
                return m[0]
        if len(candidates) == 1:
            return candidates[0]
        if not candidates:
            raise DownloadError("no file matching the training-archive pattern was found (is the data-access request approved? Does the project "
                                "list the training data under another name?). Set SYNAPSE_ENTITY_ID to the entity id of the archive you want.")
        listing = "\n".join(f"  {c.id}  {c.name}  ({(c.size or 0) / 2**30:.2f} GiB)  in {c.folder or '/'}" for c in candidates)
        raise DownloadError(f"{len(candidates)} candidate archives - refusing to guess which is the BraTS 2023 glioma training set:\n{listing}\n"
                            "Set SYNAPSE_ENTITY_ID to the right id and re-run.")

    # ---- verification
    def verify_local(self, remote: RemoteFile, path: Path, full_md5: bool = False) -> dict:
        """Check an existing local copy. Fast path trusts a matching record (size + mtime); ``full_md5`` always re-hashes."""
        if not path.is_file():
            return {"ok": False, "reason": "missing"}
        st = path.stat()
        if remote.size is not None and st.st_size != remote.size:
            return {"ok": False, "reason": f"size {st.st_size} != expected {remote.size} (incomplete download?)"}
        rec = self._records().get("files", {}).get(remote.name)
        if rec and not full_md5 and rec.get("size") == st.st_size and rec.get("mtime_ns") == st.st_mtime_ns and (remote.md5 is None or rec.get("md5") == remote.md5):
            return {"ok": True, "reason": "matches verification record", "md5": rec["md5"], "hashed": False}
        md5 = md5_file(path, progress=self._progress(path.name, st.st_size))
        if remote.md5 is not None and md5 != remote.md5:
            return {"ok": False, "reason": f"md5 {md5} != Synapse md5 {remote.md5}", "md5": md5, "hashed": True}
        return {"ok": True, "reason": "md5 matches Synapse" if remote.md5 else "no remote md5 available: size-only check", "md5": md5, "hashed": True}

    def _progress(self, name: str, total: int):
        state = {"next": 0.25}

        def cb(done: int, tot: int):
            if tot and done / tot >= state["next"]:
                self.log(f"    hashing {name}: {done / tot:.0%}")
                state["next"] += 0.25
        return cb

    def _check_space(self, size: Optional[int]) -> None:
        if not size:
            return
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(self.raw_dir).free
        need = int(size * 1.02) + 2 * 2 ** 30
        if free < need:
            raise DownloadError(f"not enough free space in {self.raw_dir}: need ~{need / 2**30:.1f} GiB, have {free / 2**30:.1f} GiB. "
                                "Free Google Drive space (or upgrade the Google One plan) and re-run.")

    # ---- download
    def ensure(self, remote: RemoteFile, reverify: bool = False) -> Path:
        """Return the verified local path of ``remote``, downloading only when necessary."""
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        dest = self.raw_dir / remote.name
        if dest.exists():
            chk = self.verify_local(remote, dest, full_md5=reverify)
            if chk["ok"]:
                self._save_record(remote, dest, chk["md5"])
                self.log(f"  {remote.name}: already on Drive and verified ({chk['reason']}) - nothing to download")
                return dest
            self.log(f"  {remote.name}: existing copy rejected ({chk['reason']}) - downloading again")
        self._check_space(remote.size)
        last = None
        for attempt in range(1, self.max_retries + 1):
            try:
                self.log(f"  downloading {remote.name} ({(remote.size or 0) / 2**30:.2f} GiB), attempt {attempt}/{self.max_retries} ...")
                got = Path(self.backend.download(remote.id, self.raw_dir))
                if got != dest and got.exists():
                    os.replace(got, dest)
                break
            except (SynapseAuthError, SynapseAccessError, FileNotFoundError):
                raise
            except Exception as exc:  # transient network / server problem
                last = redact(exc, self._secrets)
                self.log(f"    attempt {attempt} failed: {last[:300]}")
                if attempt < self.max_retries:
                    wait = min(self.backoff_s * 2 ** (attempt - 1), 120.0)
                    self.log(f"    retrying in {wait:.0f}s")
                    self.sleep(wait)
        else:
            raise DownloadError(f"download of {remote.name} failed after {self.max_retries} attempts: {last}")
        chk = self.verify_local(remote, dest, full_md5=True)
        if not chk["ok"]:
            bad = dest.with_suffix(dest.suffix + ".corrupt")
            os.replace(dest, bad)
            raise DownloadError(f"downloaded file failed verification ({chk['reason']}); moved to {bad.name}. Re-run the cell to download it again.")
        self._save_record(remote, dest, chk["md5"])
        self.log(f"  {remote.name}: downloaded and verified ({chk['reason']})")
        return dest

    def summary(self) -> dict:
        return {k: {kk: v[kk] for kk in ("entity_id", "size", "md5", "verified_utc")} for k, v in self._records().get("files", {}).items()}
