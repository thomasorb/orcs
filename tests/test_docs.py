"""Run the examples of the documentation (docs/fit_regions.rst).

All the python blocks of a page are run in the same namespace, in their
order. The blocks with the option ``:class: needs-data`` are skipped:
they need an internet connection or real data.
"""
import os
import re

import simcube

PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    '..', 'docs', 'fit_regions.rst')


def get_blocks(path):
    """Return the python blocks of a page.

    :param path: Path to a rst file.

    :return: A list of tuples (number of the first line, code).
    """
    with open(path, encoding='utf-8') as f:
        lines = f.read().split('\n')
    blocks = list()
    i = 0
    while i < len(lines):
        if lines[i].strip() != '.. code-block:: python':
            i += 1
            continue
        i += 1
        skipped = False
        while lines[i].strip().startswith(':'):
            skipped = skipped or 'needs-data' in lines[i]
            i += 1
        start = i
        # the block ends at the first line which is not indented
        while i < len(lines) and (
                not lines[i].strip() or re.match(r'   \s*\S', lines[i])):
            i += 1
        if not skipped:
            blocks.append(
                (start + 1, '\n'.join(line[3:] for line in lines[start:i])))
    return blocks


def test_fit_regions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    simcube.make_spectral_cube('cube.hdf5')
    namespace = {'__name__': 'docs'}
    for line, code in get_blocks(PAGE):
        # empty lines are added to get the right line number in the errors
        exec(compile('\n' * (line - 1) + code, PAGE, 'exec'), namespace)
    # the example gives the right velocity
    vel = simcube.get_truth()['vel'][12, 10]
    assert abs(namespace['velocity'][4, 3, 0] - vel) < 10
