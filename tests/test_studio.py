import os
import time
import unittest

import numpy as np

try:
    from PySide6.QtWidgets import QApplication
except ImportError:
    QApplication = None


@unittest.skipUnless(QApplication, "optional PySide6-Essentials")
class StudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.app = QApplication.instance() or QApplication([])

    def test_projection_center_and_seam(self):
        from learning_gcm.studio import render
        lat = np.array([-.6, .6])
        f = np.array([[10,20,30,40],[10,20,30,40]])
        def draw(lon):
            return render(f,lat,41,41,lon,0,True,10,40)
        np.testing.assert_array_equal(draw(0)[20,20], [33,55,106])
        np.testing.assert_array_equal(draw(2*np.pi), draw(0))
        np.testing.assert_array_equal(draw(0)[0,0], [18,30,45])
        self.assertFalse(np.array_equal(draw(0), draw(np.pi)))

    def test_live_window_then_replay(self):
        from learning_gcm.studio import Studio
        window = Studio()
        try:
            window.show()
            self.app.processEvents()
            window.start_run()
            deadline = time.monotonic()+60
            while window.worker is not None and time.monotonic()<deadline:
                self.app.processEvents()
                time.sleep(.01)
            self.assertIsNone(window.worker)
            self.assertEqual(window.state.steps,48)
            self.assertGreater(len(window.frames),2)
            window.projection.setCurrentIndex(1)
            window.variable.setCurrentIndex(1)
            window.level.setCurrentIndex(0)
            window.timeline.setValue(0)
            self.app.processEvents()
            self.assertEqual(window.map.frame["date"], "2000-01-01T00:00:00")
            self.assertFalse(window.map.globe)
            self.assertFalse(window.grab().isNull())
        finally:
            window.close()
