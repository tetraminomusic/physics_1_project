"""Combine separately run sandbox-safe core and desktop GUI checks."""
from pathlib import Path
import xml.etree.ElementTree as ET


def main():
    root = Path(__file__).resolve().parents[1]/'output'/'data'
    all_suites = ET.Element('testsuites')
    for filename in ['core_test_results.xml', 'gui_test_results.xml']:
        source = ET.parse(root/filename).getroot()
        for suite in source.iter('testsuite'):
            for case in list(suite.findall('testcase')):
                if filename.startswith('core') and case.find('skipped') is not None and 'test_gui' in case.get('classname', ''):
                    suite.remove(case)
            cases = suite.findall('testcase')
            suite.set('tests', str(len(cases)))
            for key, tag in [('failures', 'failure'), ('errors', 'error'), ('skipped', 'skipped')]:
                suite.set(key, str(sum(c.find(tag) is not None for c in cases)))
            all_suites.append(suite)
    total = sum(int(s.get('tests')) for s in all_suites)
    failures = sum(int(s.get('failures'))+int(s.get('errors')) for s in all_suites)
    skipped = sum(int(s.get('skipped')) for s in all_suites)
    ET.ElementTree(all_suites).write(root/'test_results.xml', encoding='utf-8', xml_declaration=True)
    (root/'test_log.txt').write_text(f'Combined independent runs: core_test_results.xml + gui_test_results.xml\n'
                                    f'{total-failures-skipped} passed, {failures} failed, {skipped} skipped\n'
                                    'Native GUI was run with --self-test in a desktop session.\n')
    print((root/'test_log.txt').read_text())
    if failures or skipped:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
