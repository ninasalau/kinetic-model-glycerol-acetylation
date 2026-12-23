"""Installs, in the Python that runs this file, the packages that are missing. It can be run from the Spyder console.

Packages that are already installed are not changed. PyTorch is only needed to repeat the ANN architecture search
(RUN_SEARCH = True in ml_ann_R1.py) and is not installed here.
"""
import importlib.metadata
import os
import re
import subprocess
import sys


def main():
    """Returns True if something was installed."""
    folder = os.path.dirname(os.path.abspath(__file__))
    missing = []
    for line in open(os.path.join(folder, 'requirements.txt'), encoding='utf-8'):
        req, _, marker = line.split('#')[0].strip().partition(';')
        if not req:
            continue
        new_python = sys.version_info >= (3, 13)
        if marker and ('<' in marker) == new_python:            # line written for another Python version
            continue
        name, version = re.match(r'([\w-]+)(?:==(\S+))?', req.strip()).groups()
        try:
            found = importlib.metadata.version(name)
            print(f'{name:<13s} {found}' + (f'  (tested with {version})' if version and found != version else ''))
        except importlib.metadata.PackageNotFoundError:
            if name == 'torch':
                print(f'{name:<13s} missing (optional, only for the ANN architecture search)')
                continue
            print(f'{name:<13s} missing')
            missing.append(req.strip())
    if not missing:
        print('All packages are installed.')
        return False
    print('\nInstalling:', ' '.join(missing), '\nThis may take several minutes.', flush=True)
    p = subprocess.Popen([sys.executable, '-m', 'pip', 'install', *missing], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
    for line in p.stdout:
        print(line, end='', flush=True)
    if p.wait() != 0:
        raise RuntimeError('The installation failed. See the messages above.')
    return True


if __name__ == '__main__':
    if main():
        print('\nInstalled. Restart the console before running the other files.')
