# Runs the TF.js converter without TF-DF, which is only used for TF-DF models and does not install on Python 3.13.
import sys, types
for name in ['tensorflow_decision_forests']:
    sys.modules[name] = types.ModuleType(name)
from tensorflowjs.converters.converter import pip_main
sys.argv = ['tensorflowjs_converter'] + sys.argv[1:]
pip_main()
