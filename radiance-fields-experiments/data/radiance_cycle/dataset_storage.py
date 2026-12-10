"""Losslessly archive and restore completed experiment datasets."""
import gzip
import hashlib
from pathlib import Path
import shutil
import subprocess
from tempfile import NamedTemporaryFile


def _hash(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def restore_dataset(path, expected_sha256=None):
    """Restore an archived dataset atomically when an old experiment is reopened."""
    path = Path(path)
    if path.is_file():
        return path
    archive = path.with_name(path.name + '.gz')
    if not archive.is_file() or archive.is_symlink():
        raise FileNotFoundError(f'Missing dataset and archive: {path}')
    with NamedTemporaryFile(dir=path.parent, suffix='.dataset.tmp', delete=False) as file:
        temporary = Path(file.name)
        try:
            with gzip.open(archive, 'rb') as source:
                shutil.copyfileobj(source, file, 1024 * 1024)
            file.close()
            if expected_sha256 and _hash(temporary) != expected_sha256:
                raise ValueError(f'Archived dataset hash mismatch: {archive}')
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return path


def archive_dataset(path, expected_sha256, root):
    """Verify both copies before removing the uncompressed dataset."""
    path, root = Path(path), Path(root)
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError(f'Dataset is not a standalone regular file: {path}')
    if subprocess.run(['git', 'check-ignore', '-q', '--', str(path)], cwd=root).returncode:
        raise ValueError(f'Dataset is not ignored by Git: {path}')
    if _hash(path) != expected_sha256:
        raise ValueError(f'Dataset hash mismatch: {path}')
    archive = path.with_name(path.name + '.gz')
    with NamedTemporaryFile(dir=path.parent, suffix='.archive.tmp', delete=False) as file:
        temporary = Path(file.name)
        try:
            with path.open('rb') as source, gzip.GzipFile(fileobj=file, mode='wb', compresslevel=1, mtime=0) as target:
                shutil.copyfileobj(source, target, 1024 * 1024)
            file.close()
            digest = hashlib.sha256()
            with gzip.open(temporary, 'rb') as source:
                while chunk := source.read(1024 * 1024):
                    digest.update(chunk)
            if digest.hexdigest() != expected_sha256:
                raise ValueError(f'Archive verification failed: {path}')
            temporary.replace(archive)
            path.unlink()
        finally:
            temporary.unlink(missing_ok=True)
    return archive
