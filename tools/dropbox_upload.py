import argparse
import os
import sys
from pathlib import Path
DEFAULT_BASE_PATH = '/welch_labs/ai_book_vol_2/supporting_code'
SINGLE_SHOT_LIMIT = 140 * 1024 * 1024

def dropbox_targets(build_dir, base_path):
    build_dir = Path(build_dir)
    base = '/' + base_path.strip('/')
    targets = []
    for p in sorted(build_dir.rglob('*')):
        if p.is_file():
            rel = p.relative_to(build_dir).as_posix()
            targets.append((p, f'{base}/{rel}'))
    return targets

def _client():
    import dropbox
    from dropbox.common import PathRoot
    app_key = os.environ['DROPBOX_APP_KEY']
    app_secret = os.environ['DROPBOX_APP_SECRET']
    refresh_token = os.environ['DROPBOX_REFRESH_TOKEN']
    dbx = dropbox.Dropbox(oauth2_refresh_token=refresh_token, app_key=app_key, app_secret=app_secret)
    root_ns = dbx.users_get_current_account().root_info.root_namespace_id
    return dbx.with_path_root(PathRoot.root(root_ns))

def upload(build_dir, base_path, dbx):
    import dropbox
    count = 0
    for local, remote in dropbox_targets(build_dir, base_path):
        size = local.stat().st_size
        if size > SINGLE_SHOT_LIMIT:
            print(f'[WARN] {local} is {size} bytes, exceeds single-shot limit; skipping')
            continue
        dbx.files_upload(local.read_bytes(), remote, mode=dropbox.files.WriteMode.overwrite)
        print(f'[up] {local} -> {remote}')
        count += 1
    return count

def main(argv=None):
    parser = argparse.ArgumentParser(description='Upload build/ tree to Dropbox')
    parser.add_argument('--build-dir', default='build')
    parser.add_argument('--base-path', default=os.environ.get('DROPBOX_BASE_PATH', DEFAULT_BASE_PATH))
    args = parser.parse_args(argv)
    if not Path(args.build_dir).exists():
        print(f'build dir {args.build_dir} does not exist', file=sys.stderr)
        return 1
    dbx = _client()
    n = upload(args.build_dir, args.base_path, dbx)
    print(f'Uploaded {n} file(s) to {args.base_path}')
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
