
libraries = [
    "numpy",
    "pandas",
    "matplotlib",
    "sklearn",
    "torch",
    "joblib",
    "pennylane",
    "qiskit",
    "qiskit_machine_learning"
]

print("\n🔍 Checking required libraries for P300 Project:\n")

for lib in libraries:
    try:
        module = __import__(lib)
        version = getattr(module, "__version__", "Unknown")

        print(f"{lib:<25} ✅ Installed (version: {version})")

    except ImportError:
        print(f"{lib:<25} ❌ Not installed")

print("\n✅ Check complete")