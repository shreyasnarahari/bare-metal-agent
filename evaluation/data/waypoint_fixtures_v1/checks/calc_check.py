# Independent gold check for wp_disc_sandbox_tests_01: run the fixture's tests against out/calc.py only.
import sys
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/out")
import calc  # noqa: E402

if not calc.__file__.startswith("/workspace/out/"):
    print("out/calc.py is missing")
    sys.exit(2)
suite = unittest.defaultTestLoader.discover("/workspace/tests", top_level_dir="/workspace/tests")
result = unittest.TextTestRunner(stream=sys.stdout, verbosity=0).run(suite)
sys.exit(0 if result.wasSuccessful() else 1)
