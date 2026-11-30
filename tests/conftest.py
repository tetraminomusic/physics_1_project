import os


def pytest_addoption(parser):
    parser.addoption('--gui', action='store_true', help='Run native window tests (needs desktop session)')


def pytest_configure(config):
    if config.getoption('--gui'):
        os.environ['STRING_PROJECT_GUI_TEST'] = '1'
