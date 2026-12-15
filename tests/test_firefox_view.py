from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import view


class FirefoxViewTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.state = Path(temporary.name) / 'archive'
        self.dest = Path(temporary.name) / 'viewer'
        self.rel = Path('projects/lab/runs/experiment/files/demo.mp4')
        self.file = self.state / self.rel
        self.file.parent.mkdir(parents=True)
        self.file.write_bytes(b'video')
        for key in ('all', 'lab'):
            (self.state / ('overview-' + key + '.html')).write_text(key)
        self.run = {'project':'lab', 'id':'experiment', 'artifacts':[{'name':'demo.mp4', 'local':True}]}

    def publish(self):
        view.publish_firefox(self.state, self.dest, ['lab'], [self.run])

    def test_links_follow_atomic_replace(self):
        self.publish()
        self.assertTrue(self.file.samefile(self.dest / self.rel))
        view.save(self.state / 'overview-lab.html', 'refreshed')
        self.publish()
        self.assertEqual((self.dest / 'overview-lab.html').read_text(), 'refreshed')
        self.assertTrue((self.dest / 'overview-all.html').exists())
        self.file.unlink()
        self.publish()
        self.assertFalse((self.dest / self.rel).exists())

    def test_no_private_or_outside_files(self):
        (self.state / 'plans').mkdir()
        (self.state / 'plans/never.json').write_text('private')
        self.file.unlink()
        self.file.symlink_to(self.state / 'plans/never.json')
        self.publish()
        self.assertFalse((self.dest / self.rel).exists())
        self.assertFalse((self.dest / 'plans').exists())
        self.run['artifacts'][0]['name']='../../../../../../private'
        with self.assertRaises(ValueError):
            self.publish()
