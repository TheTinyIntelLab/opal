"""Run the Opal command line from a checkout, without installing the package: python main.py quickstart | check | train"""
import os, runpy, sys
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools", "use_checkout.py"))
from opal.cli import main
if __name__ == "__main__": sys.exit(main())
