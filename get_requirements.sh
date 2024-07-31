#!/bin/bash

# Check if the script is run from the root of a git repository
if ! git rev-parse --is-inside-work-tree > /dev/null 2>&1; then
    echo "This script must be run from the root of a git repository."
    exit 1
fi

# Create a temporary Python script to extract imports
cat << 'EOF' > extract_imports.py
import os
import ast
import sys

def extract_imports(file_path):
    with open(file_path, 'r') as file:
        try:
            tree = ast.parse(file.read())
        except SyntaxError:
            return set()

        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.add(alias.name.split('.')[0])
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0:  # absolute import
                    imports.add(node.module.split('.')[0])
        return imports

if __name__ == "__main__":
    all_imports = set()
    for file in sys.stdin.read().splitlines():
        all_imports.update(extract_imports(file))

    # Filter out standard library modules
    std_lib = set(sys.builtin_module_names)
    std_lib.update(['os', 'sys', 'math', 're', 'random', 'datetime', 'time', 'json', 'csv'])  # Add more as needed
    external_packages = all_imports - std_lib

    for package in sorted(external_packages):
        print(package)
EOF

# Find all Python files in the repository
python_files=$(git ls-files '*.py')

# Run the Python script and generate requirements.txt
echo "$python_files" | python3 extract_imports.py > requirements.txt

# Clean up the temporary Python script
rm extract_imports.py

echo "requirements.txt has been generated."
