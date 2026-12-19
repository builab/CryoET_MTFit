#!/usr/bin/env python3
"""
Command-line entry point for the MTFit processing steps.

Runs the ChimeraX plugin's own mt_fit.py, so the command line and the plugin
always give the same results. Make changes in ChimeraX-MTFit/src/, not here.

@Builab 2025
"""
import os
import runpy
import sys

# realpath so that this also works through a symlink
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
PLUGIN_SRC = os.path.join(REPO_ROOT, 'ChimeraX-MTFit', 'src')

if __name__ == '__main__':
    sys.path.insert(0, PLUGIN_SRC)
    runpy.run_path(os.path.join(PLUGIN_SRC, 'mt_fit.py'), run_name='__main__')
