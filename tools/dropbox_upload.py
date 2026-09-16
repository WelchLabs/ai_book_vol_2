"""Sync the rendered build/ tree to Dropbox, uploading only what actually changed.

CI re-renders every notebook on every push, so most runs produce bytes that are
identical to what is already in Dropbox. Every file is compared against the
remote copy with Dropbox's own content hash, and only new or genuinely different
files are uploaded — an unchanged render costs one listing call and nothing else.

    python tools/dropbox_upload.py --build-dir build            # sync
    python tools/dropbox_upload.py --build-dir build --check    # report, upload nothing
    python tools/dropbox_upload.py --build-dir build --prune    # also delete remote leftovers

Credentials come from the environment: DROPBOX_APP_KEY, DROPBOX_APP_SECRET,
DROPBOX_REFRESH_TOKEN, and optionally DROPBOX_BASE_PATH.
"""

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

DEFAULT_BASE_PATH = '/welch_labs/ai_book_vol_2/supporting_code'
HASH_BLOCK = 4 * 1024 * 1024          # Dropbox content-hash block size
SINGLE_SHOT_LIMIT = 140 * 1024 * 1024  # larger files go through an upload session
CHUNK_SIZE = 8 * 1024 * 1024
UPLOAD_RETRIES = 3


# --------------------------------------------------------------------------
# Hashing and indexing
# --------------------------------------------------------------------------

def content_hash(path):
    """Dropbox content hash: sha256 over the sha256 of each 4 MiB block."""
    digests = []
    with open(path, 'rb') as handle:
        while True:
            block = handle.read(HASH_BLOCK)
            if not block:
                break
            digests.append(hashlib.sha256(block).digest())
    return hashlib.sha256(b''.join(digests)).hexdigest()


def normalize_base(base_path):
    base = '/' + (base_path or '').strip('/')
    return '' if base == '/' else base


def local_index(build_dir, base_path):
    """Map remote path (lowercased) -> (local path, remote path, content hash)."""
    build_dir = Path(build_dir)
    base = normalize_base(base_path)
    index = {}
    for path in sorted(build_dir.rglob('*')):
        if not path.is_file() or path.name == '.DS_Store':
            continue
        remote = f'{base}/{path.relative_to(build_dir).as_posix()}'
        index[remote.lower()] = (path, remote, content_hash(path))
    return index


def remote_index(dbx, base_path):
    """Map remote path (lowercased) -> content hash, for everything under base."""
    import dropbox

    base = normalize_base(base_path)
    index = {}
    try:
        result = dbx.files_list_folder(base, recursive=True)
    except dropbox.exceptions.ApiError as exc:
        error = getattr(exc, 'error', None)
        if error is not None and error.is_path() and error.get_path().is_not_found():
            return index                      # first run: the folder does not exist yet
        raise
    while True:
        for entry in result.entries:
            if isinstance(entry, dropbox.files.FileMetadata):
                index[entry.path_lower] = entry.content_hash
        if not result.has_more:
            return index
        result = dbx.files_list_folder_continue(result.cursor)


def plan_sync(local, remote):
    """Split the local index into new / changed / unchanged, plus remote leftovers."""
    new, changed, unchanged = [], [], []
    for key, entry in sorted(local.items()):
        if key not in remote:
            new.append(entry)
        elif remote[key] != entry[2]:
            changed.append(entry)
        else:
            unchanged.append(entry)
    remote_only = sorted(set(remote) - set(local))
    return new, changed, unchanged, remote_only


# --------------------------------------------------------------------------
# Transfer
# --------------------------------------------------------------------------

def _client():
    import dropbox
    from dropbox.common import PathRoot

    missing = [name for name in ('DROPBOX_APP_KEY', 'DROPBOX_APP_SECRET', 'DROPBOX_REFRESH_TOKEN')
               if not os.environ.get(name)]
    if missing:
        raise SystemExit(f'missing Dropbox credentials: {", ".join(missing)}')
    dbx = dropbox.Dropbox(oauth2_refresh_token=os.environ['DROPBOX_REFRESH_TOKEN'],
                          app_key=os.environ['DROPBOX_APP_KEY'],
                          app_secret=os.environ['DROPBOX_APP_SECRET'])
    account = dbx.users_get_current_account()
    root_ns = account.root_info.root_namespace_id
    return dbx.with_path_root(PathRoot.root(root_ns)), account


def _upload_one(dbx, local, remote):
    import dropbox

    mode = dropbox.files.WriteMode.overwrite
    size = local.stat().st_size
    if size <= SINGLE_SHOT_LIMIT:
        dbx.files_upload(local.read_bytes(), remote, mode=mode, mute=True)
        return
    with open(local, 'rb') as handle:                     # chunked session for big files
        chunk = handle.read(CHUNK_SIZE)
        session = dbx.files_upload_session_start(chunk)
        cursor = dropbox.files.UploadSessionCursor(session_id=session.session_id,
                                                   offset=handle.tell())
        commit = dropbox.files.CommitInfo(path=remote, mode=mode, mute=True)
        while handle.tell() < size:
            chunk = handle.read(CHUNK_SIZE)
            if size - handle.tell() <= 0:
                dbx.files_upload_session_finish(chunk, cursor, commit)
                return
            dbx.files_upload_session_append_v2(chunk, cursor)
            cursor.offset = handle.tell()
        dbx.files_upload_session_finish(b'', cursor, commit)


def upload_entries(dbx, entries, label, dry_run=False):
    """Upload a batch, retrying transient failures. Returns (uploaded, failed)."""
    uploaded = failed = 0
    for local, remote, _ in entries:
        if dry_run:
            print(f'  [{label}] {remote} (dry run)')
            uploaded += 1
            continue
        for attempt in range(1, UPLOAD_RETRIES + 1):
            try:
                _upload_one(dbx, local, remote)
                print(f'  [{label}] {remote}')
                uploaded += 1
                break
            except Exception as exc:
                if attempt == UPLOAD_RETRIES:
                    print(f'  [FAIL] {remote}: {exc!r}', file=sys.stderr)
                    failed += 1
                else:
                    time.sleep(2 ** attempt)
    return uploaded, failed


def prune_entries(dbx, remote_only, dry_run=False):
    deleted = failed = 0
    for remote in remote_only:
        if dry_run:
            print(f'  [prune] {remote} (dry run)')
            deleted += 1
            continue
        try:
            dbx.files_delete_v2(remote)
            print(f'  [prune] {remote}')
            deleted += 1
        except Exception as exc:
            print(f'  [FAIL] delete {remote}: {exc!r}', file=sys.stderr)
            failed += 1
    return deleted, failed


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description='Sync the build/ tree to Dropbox')
    parser.add_argument('--build-dir', default='build')
    parser.add_argument('--base-path', default=os.environ.get('DROPBOX_BASE_PATH', DEFAULT_BASE_PATH))
    parser.add_argument('--check', '--dry-run', dest='check', action='store_true',
                        help='report what would change and upload nothing')
    parser.add_argument('--prune', action='store_true',
                        help='delete remote files that no longer exist locally')
    parser.add_argument('--list-unchanged', action='store_true')
    args = parser.parse_args(argv)

    build_dir = Path(args.build_dir)
    if not build_dir.is_dir():
        print(f'build dir {build_dir} does not exist', file=sys.stderr)
        return 1
    base = normalize_base(args.base_path)

    local = local_index(build_dir, base)
    if not local:
        print(f'no files found under {build_dir}; nothing to sync', file=sys.stderr)
        return 1

    dbx, account = _client()
    print(f'Dropbox account: {account.email} -> {base or "/"}')
    remote = remote_index(dbx, base)
    new, changed, unchanged, remote_only = plan_sync(local, remote)

    print(f'{len(local)} local file(s): {len(new)} new, {len(changed)} changed, '
          f'{len(unchanged)} identical, {len(remote_only)} remote-only')
    if args.list_unchanged:
        for _, path, _ in unchanged:
            print(f'  [same] {path}')

    uploaded, failed = upload_entries(dbx, new, 'new', args.check)
    up2, fail2 = upload_entries(dbx, changed, 'changed', args.check)
    uploaded += up2
    failed += fail2

    deleted = 0
    if remote_only:
        if args.prune:
            deleted, fail3 = prune_entries(dbx, remote_only, args.check)
            failed += fail3
        else:
            print(f'{len(remote_only)} remote file(s) no longer produced by the render '
                  f'(re-run with --prune to delete them):')
            for path in remote_only[:20]:
                print(f'  [stale] {path}')
            if len(remote_only) > 20:
                print(f'  ... and {len(remote_only) - 20} more')

    if args.check:
        print(f'check only: {uploaded} file(s) would be uploaded, {deleted} deleted')
        return 0
    if not uploaded and not deleted:
        print('Dropbox already matches this render; nothing uploaded')
    else:
        print(f'Uploaded {uploaded} file(s), deleted {deleted}, '
              f'left {len(unchanged)} unchanged under {base or "/"}')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
