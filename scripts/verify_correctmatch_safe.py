
import os

# Important on Mac: initialise Julia/CorrectMatch before any torch/transformers import.
os.environ.setdefault("PYTHON_JULIACALL_HANDLE_SIGNALS", "yes")
os.environ.setdefault("PYTHON_JULIACALL_THREADS", "1")

print("Checking Python correctmatch import...")
import correctmatch
print("Python correctmatch import: OK")

print("Checking Julia CorrectMatch import...")
from juliacall import Main as jl
jl.seval("using CorrectMatch")
print("Julia CorrectMatch import: OK")

print("CORRECTMATCH_READY")
