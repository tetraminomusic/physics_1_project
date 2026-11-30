import os


def pytest_addoption(parser):
    parser.addoption('--gui', action='store_true', help='Run native window tests (needs desktop session)')


def pytest_configure(config):
    if config.getoption('--gui'):
        os.environ['STRINGLAB_GUI_TEST'] = '1'
