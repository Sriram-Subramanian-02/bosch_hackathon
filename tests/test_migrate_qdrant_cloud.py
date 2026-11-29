import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import migrate_qdrant_cloud as migration


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root / '.data').mkdir()
        (self.root / 'backups' / 'exports').mkdir(parents=True)
        self.snapshot = self.root / 'backups' / 'exports' / 'test.snapshot'
        self.snapshot.write_bytes(b'verified backup')
        self.checksum = hashlib.sha256(self.snapshot.read_bytes()).hexdigest()
        (self.root / '.data' / 'index-report-test.json').write_text(json.dumps({
            'collections': {'test': {'points': 4, 'snapshot': 'test.snapshot'}},
        }))
        self.source = Mock()
        self.source.list_snapshots.return_value = [SimpleNamespace(
            name='test.snapshot', checksum=self.checksum,
        )]
        self.source.count.return_value = SimpleNamespace(count=4)
        self.patch = patch.object(migration, 'ROOT', self.root)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_loads_rebuild_report_without_manual_manifest(self):
        self.assertEqual(migration.load_verified_snapshot(self.source, 'test'),
                         (self.snapshot, self.checksum))

    def test_rejects_changed_snapshot_bytes(self):
        self.snapshot.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            migration.load_verified_snapshot(self.source, 'test')

    def test_rejects_changed_source_count(self):
        self.source.count.return_value.count = 5
        with self.assertRaisesRegex(ValueError, 'local count changed'):
            migration.load_verified_snapshot(self.source, 'test')

    def test_requires_server_checksum(self):
        self.source.list_snapshots.return_value[0].checksum = None
        with self.assertRaisesRegex(ValueError, 'no checksum'):
            migration.load_verified_snapshot(self.source, 'test')


if __name__ == '__main__':
    unittest.main()
