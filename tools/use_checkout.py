"""Make `import opal` mean this checkout's src/ folder, so repository scripts run without installing the package (numpy + pandas suffice
for the few-shot model). An `opal` that is already imported is left alone. Usage, with ROOT the repository root:
  runpy.run_path(os.path.join(ROOT, "tools", "use_checkout.py"))"""
import importlib.util, os, sys
SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if "opal" not in sys.modules:
    spec = importlib.util.spec_from_file_location("opal", os.path.join(SRC, "__init__.py"), submodule_search_locations=[SRC])
    module = importlib.util.module_from_spec(spec); sys.modules["opal"] = module; spec.loader.exec_module(module)
