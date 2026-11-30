if __name__ == '__main__':
    import sys
    if '--self-test' in sys.argv:
        import pytest
        raise SystemExit(pytest.main(['--gui', 'tests/test_gui.py', '-q', '--junitxml=output/data/gui_test_results.xml']))
    from string_project.gui import main
    main()
