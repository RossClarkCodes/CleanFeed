"""CleanFeed desktop app (PySide6). Run with ``python -m cleanfeed.app [video]``.

Qt is imported only by ``window``/``view``; ``engine``, ``scheduler``, ``audio``, ``export`` and
``sources`` are Qt-free so they can be tested and reused (e.g. for live sources) without a GUI.
"""
