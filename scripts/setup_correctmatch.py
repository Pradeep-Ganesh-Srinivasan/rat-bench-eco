
import os

os.environ.setdefault("PYTHON_JULIACALL_HANDLE_SIGNALS", "yes")
os.environ.setdefault("PYTHON_JULIACALL_THREADS", "1")

print("Step 1: starting Julia through juliacall...")
from juliacall import Main as jl

print("Step 2: installing Julia dependencies DataFrames and CorrectMatch...")
julia_code = '\nimport Pkg\ntry\n    Pkg.Registry.add("General")\ncatch e\n    println("Registry add skipped or already present: ", e)\nend\nPkg.add("DataFrames")\nPkg.add("CorrectMatch")\n'
jl.seval(julia_code)

print("Step 3: testing Julia CorrectMatch...")
jl.seval("using CorrectMatch")
print("Julia CorrectMatch import: OK")

print("Step 4: testing Python correctmatch...")
import correctmatch
print("Python correctmatch import: OK")

print("CORRECTMATCH_READY")
