"""Self-tests for the Dropbox sync: python tools/test_dropbox_upload.py

Nothing here talks to Dropbox; the client is faked, so the tests run offline.
"""

import hashlib
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dropbox_upload as d  # noqa: E402


class FakeDropbox:
    """Records what a sync would have done."""

    def __init__(self, listing=None):
        self.uploaded = []
        self.deleted = []
        self.listing = listing or {}

    def files_delete_v2(self, path):
        self.deleted.append(path)


def build_tree(root, files):
    for name, payload in files.items():
        path = Path(root) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload if isinstance(payload, bytes) else payload.encode())


def test_content_hash_matches_dropbox_algorithm():
    with tempfile.TemporaryDirectory() as tmp:
        small = Path(tmp) / 'small.svg'
        small.write_bytes(b'<svg/>')
        assert d.content_hash(small) == hashlib.sha256(
            hashlib.sha256(b'<svg/>').digest()).hexdigest()

        payload = b'x' * (d.HASH_BLOCK + 17)          # spans two blocks
        big = Path(tmp) / 'big.bin'
        big.write_bytes(payload)
        expected = hashlib.sha256(
            hashlib.sha256(payload[:d.HASH_BLOCK]).digest()
            + hashlib.sha256(payload[d.HASH_BLOCK:]).digest()).hexdigest()
        assert d.content_hash(big) == expected


def test_normalize_base():
    assert d.normalize_base('/welch_labs/x/') == '/welch_labs/x'
    assert d.normalize_base('welch_labs/x') == '/welch_labs/x'
    assert d.normalize_base('/') == ''
    assert d.normalize_base('') == ''


def test_local_index_maps_repo_layout_to_remote_paths():
    with tempfile.TemporaryDirectory() as tmp:
        build_tree(tmp, {'03-resnets/03_resnets/a.svg': 'a',
                         '03-resnets/03_resnets/images/b.png': 'b',
                         '.DS_Store': 'junk'})
        index = d.local_index(tmp, '/base')
        assert sorted(remote for _, remote, _ in index.values()) == [
            '/base/03-resnets/03_resnets/a.svg',
            '/base/03-resnets/03_resnets/images/b.png']
        assert all(key == key.lower() for key in index)   # Dropbox is case-insensitive


def test_plan_sync_splits_new_changed_and_identical():
    local = {
        '/b/new.svg': (Path('new.svg'), '/b/new.svg', 'hash-new'),
        '/b/changed.svg': (Path('changed.svg'), '/b/changed.svg', 'hash-local'),
        '/b/same.svg': (Path('same.svg'), '/b/same.svg', 'hash-same'),
    }
    remote = {'/b/changed.svg': 'hash-remote', '/b/same.svg': 'hash-same',
              '/b/gone.svg': 'hash-old'}
    new, changed, unchanged, remote_only = d.plan_sync(local, remote)
    assert [e[1] for e in new] == ['/b/new.svg']
    assert [e[1] for e in changed] == ['/b/changed.svg']
    assert [e[1] for e in unchanged] == ['/b/same.svg']
    assert remote_only == ['/b/gone.svg']


def test_unchanged_render_uploads_nothing():
    with tempfile.TemporaryDirectory() as tmp:
        build_tree(tmp, {'a.svg': 'a', 'images/b.png': 'b'})
        local = d.local_index(tmp, '/base')
        remote = {key: entry[2] for key, entry in local.items()}
        new, changed, unchanged, remote_only = d.plan_sync(local, remote)
        assert (new, changed, remote_only) == ([], [], [])
        assert len(unchanged) == 2


def test_upload_retries_then_gives_up(monkeypatched=None):
    attempts = []

    def flaky(dbx, local, remote):
        attempts.append(remote)
        if len(attempts) < 3:
            raise RuntimeError('rate limited')

    original, d._upload_one, d_sleep = d._upload_one, flaky, d.time.sleep
    d.time.sleep = lambda _: None
    try:
        uploaded, failed = d.upload_entries(FakeDropbox(), [(Path('a'), '/b/a.svg', 'h')], 'new')
        assert (uploaded, failed) == (1, 0) and len(attempts) == 3

        attempts.clear()
        d._upload_one = lambda dbx, local, remote: (_ for _ in ()).throw(RuntimeError('nope'))
        uploaded, failed = d.upload_entries(FakeDropbox(), [(Path('a'), '/b/a.svg', 'h')], 'new')
        assert (uploaded, failed) == (0, 1)
    finally:
        d._upload_one, d.time.sleep = original, d_sleep


def test_check_mode_uploads_nothing_and_prune_is_opt_in():
    with tempfile.TemporaryDirectory() as tmp:
        build_tree(tmp, {'a.svg': 'a'})
        fake = FakeDropbox()
        calls = []
        original_client, original_remote, original_upload = d._client, d.remote_index, d._upload_one
        d._client = lambda: (fake, type('Account', (), {'email': 'test@example.com'})())
        d.remote_index = lambda dbx, base: {'/base/old.svg': 'stale-hash'}
        d._upload_one = lambda dbx, local, remote: calls.append(remote)
        try:
            assert d.main(['--build-dir', tmp, '--base-path', '/base', '--check']) == 0
            assert calls == [] and fake.deleted == []

            assert d.main(['--build-dir', tmp, '--base-path', '/base']) == 0
            assert calls == ['/base/a.svg']          # new file uploaded
            assert fake.deleted == []                # stale file left alone by default

            calls.clear()
            assert d.main(['--build-dir', tmp, '--base-path', '/base', '--prune']) == 0
            assert fake.deleted == ['/base/old.svg']
        finally:
            d._client, d.remote_index, d._upload_one = original_client, original_remote, original_upload


def test_missing_build_dir_fails_loudly():
    assert d.main(['--build-dir', '/definitely/not/here']) == 1


def test_remote_index_pages_and_ignores_folders():
    try:
        import dropbox
    except ImportError:
        print('       (skipped: dropbox package not installed)')
        return

    def meta(path, digest):
        return dropbox.files.FileMetadata(name=path.rsplit('/', 1)[-1], path_lower=path,
                                          path_display=path, content_hash=digest)

    h1, h2 = 'a' * 64, 'b' * 64
    page1 = type('Result', (), {'entries': [meta('/base/a.svg', h1),
                                            dropbox.files.FolderMetadata(name='images',
                                                                         path_lower='/base/images')],
                                'has_more': True, 'cursor': 'c1'})()
    page2 = type('Result', (), {'entries': [meta('/base/images/b.png', h2)],
                                'has_more': False, 'cursor': 'c2'})()

    class Paging(FakeDropbox):
        def files_list_folder(self, path, recursive=False):
            assert path == '/base' and recursive
            return page1

        def files_list_folder_continue(self, cursor):
            assert cursor == 'c1'
            return page2

    assert d.remote_index(Paging(), '/base') == {'/base/a.svg': h1, '/base/images/b.png': h2}


def main():
    tests = [value for name, value in sorted(globals().items()) if name.startswith('test_')]
    failures = 0
    for test in tests:
        try:
            test()
            print(f'  ok   {test.__name__}')
        except Exception as exc:
            failures += 1
            print(f'  FAIL {test.__name__}: {exc!r}')
    print(f'{len(tests) - failures}/{len(tests)} passed')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
