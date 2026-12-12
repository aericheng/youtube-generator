"""Run s4/ep03/exp/run_all.py with a hard cap on this process's GPU memory (so a growing allocator cache cannot fill the card)."""
import runpy, sys, os, torch
torch.cuda.set_per_process_memory_fraction(0.55, 0)
sys.argv = ["run_all.py"] + sys.argv[1:]
sys.path.insert(0, os.getcwd())
runpy.run_path("run_all.py", run_name="__main__")
