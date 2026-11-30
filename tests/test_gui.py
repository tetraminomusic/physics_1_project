"""Opt-in native GUI integration test; needs a macOS desktop session.

Run STRING_PROJECT_GUI_TEST=1 .venv/bin/python -m pytest tests/test_gui.py -q
The test exercises our own widgets and handlers, and closes its own window.
"""
import os
import time
import pytest

pytestmark = pytest.mark.skipif(os.environ.get('STRING_PROJECT_GUI_TEST') != '1', reason='Native window requires STRING_PROJECT_GUI_TEST=1 and desktop access')


def test_window_controls_and_background_worker(monkeypatch):
    import tkinter as tk
    from string_project.gui import StringProject
    root = tk.Tk()
    app = StringProject(root)
    try:
        root.update()
        app.vars['duration'].set(.25)
        app.vars['tension'].set(80)
        app.calculate()
        deadline = time.monotonic()+60
        while app.busy and time.monotonic() < deadline:
            root.update()
            time.sleep(.02)
        assert not app.busy, 'Worker did not finish'
        assert app.result is not None, app.status.get()
        assert app.result.parameters.tension == 80
        assert app.audio_path.exists()
        assert 'Готово' in app.status.get()
        for tab in range(5):
            app.notebook.select(tab)
            root.update()
        # Click-event path as well as programmatic selection.
        from types import SimpleNamespace
        for x in range(2, app.notebook.winfo_width(), 2):
            try:
                if app.notebook.index(f'@{x},12') == 1:
                    app.select_tab_at_pointer(SimpleNamespace(x=x, y=12))
                    break
            except tk.TclError:
                continue
        root.update()
        assert app.notebook.index('current') == 1
        assert len(app.axes['spectrogram'].collections) == 1
        assert app.canvases['spectrogram'].get_tk_widget().winfo_width() > 200
        raw = app.result.audio.copy()
        original = app.listening_audio.copy()
        app.eq_gains[5].set(12)
        app.eq_changed(5)
        app.refresh_equalizer()
        import numpy as np
        assert not np.allclose(app.listening_audio, original)
        np.testing.assert_array_equal(app.result.audio, raw)
        app.analysis.set('После эквалайзера')
        app.redraw_spectral()
        app.notebook.select(1)
        root.update()
        assert app.axes['spectrogram'].collections[0].get_array().size > 0
        assert app.canvases['spectrogram'].get_tk_widget().winfo_ismapped()
        app.eq_volume.set(0)
        app.eq_dirty = True
        app.refresh_equalizer()
        assert np.max(abs(app.listening_audio)) == 0
        app.reset_equalizer()
        app.refresh_equalizer()
        if __import__('sys').platform == 'darwin':
            calls = []
            class FakePlayer:
                def __init__(self): self.alive = True
                def poll(self): return None if self.alive else 0
                def terminate(self): self.alive = False
            def player(*args, **kwargs):
                calls.append(args)
                return FakePlayer()
            monkeypatch.setattr('string_project.gui.subprocess.Popen', player)
            app.play()
            assert len(calls) == 1
            app.eq_gains[4].set(8)
            app.eq_dirty = True
            app.refresh_equalizer()
            assert len(calls) == 2
            assert app.play_started is not None
            app.stop_audio()
        app.vars['tension'].set(90)
        app.slider_changed('tension')
        assert 'Параметры изменены' in app.status.get()
        app.frets.set(True)
        assert app.parameters().frets
        app.preset.set('Гитара · 6-я струна')
        app.load_preset()
        assert app.parameters().linear_density == .0065
        app.toggle_animation()
        app.stop_audio()
        root.update()
    finally:
        app.close()
