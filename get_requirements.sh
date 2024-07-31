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
import json
import importlib.util

# Mapping of import names to pip package names
PACKAGE_MAPPING = {
    'PIL': 'Pillow',
    'cv2': 'opencv-python',
    'sklearn': 'scikit-learn',
    # Add more mappings as needed
}

# Packages to exclude
EXCLUDED_PACKAGES = {'psfcraft', 'psfzernet', 'os'}

def is_installable_package(package_name):
    # Check if it's a built-in module
    if package_name in sys.builtin_module_names:
        return False

    # Check if it's already installed or a standard library module
    spec = importlib.util.find_spec(package_name)
    if spec is None:
        return True  # Not found, so it might be installable

    # If it's found, check if it's in the standard library
    return not spec.origin.startswith(sys.prefix)

def extract_imports(file_path):
    with open(file_path, 'r') as file:
        try:
            if file_path.endswith('.ipynb'):
                notebook = json.load(file)
                code_cells = [cell for cell in notebook['cells'] if cell['cell_type'] == 'code']
                code = "\n".join("".join(cell['source']) if isinstance(cell['source'], list) else cell['source'] for cell in code_cells)
                tree = ast.parse(code)
            else:
                tree = ast.parse(file.read())
        except (SyntaxError, json.JSONDecodeError) as e:
            print(f"Error parsing file: {file_path} - {e}", file=sys.stderr)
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

    # Filter out non-installable packages, map to correct package names, and sort
    installable_packages = sorted(
        PACKAGE_MAPPING.get(package, package)
        for package in all_imports
        if is_installable_package(package) and package not in EXCLUDED_PACKAGES
    )

    for package in installable_packages:
        print(package)
EOF

# Find all Python files and Jupyter notebooks in the repository
python_files=$(git ls-files '*.py' '*.ipynb')

# Run the Python script and generate requirements.txt
echo "$python_files" | python3 extract_imports.py > requirements.txt

# Clean up the temporary Python script
rm extract_imports.py

echo "requirements.txt has been generated."
