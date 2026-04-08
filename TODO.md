Goal : prepare the code publication

instructions:
- environnement: use nix-shell with the shell.nix file
- track changes git, commit often, comment your commits with a short, clear and explicite message, the commit history should help other developers to understand the evolution of the codebase and the rationale behind each change, commit should be as atomic as possible, meaning that each commit should represent a single logical change to the codebase, this will make it easier for other developers to review and understand the changes, and also to revert specific or cherry picked changes

TODO:
- [ ] update the python packaging
    - [ ] initialize the package with a pyproject.toml file
    - [ ] remove the old setup.py file
    - [ ] update the README.md file to include installation instructions and usage examples

- [ ] review and update the codebase
    - [ ] read the code in the psfzernet/ directory
    - [ ] review and update the code to ensure it is clean, well-documented, and follows best practices for Python development
    - [ ] implement tests for the codebase, if not already available, and ensure that they are comprehensive and cover all major functionalities of the psfzernet project, goal here is not to achieve 100% test coverage but to ensure that the critical components of the code are well-tested and that the tests are reliable and easy to run for other developers who may want to contribute to the project in the future, good test should allow a new contributor to identify where a failure come from in the codebase and understand the expected behavior of the code being tested

- [ ] get context from paper
    - [ ] read paper/Proceeding_SPIE_ZerNet_2024.pdf
    - [ ] extract key points and insights relevant to the psfzernet project, the methodology, results, and conclusions

- [ ] update the documentation
    - [ ] read the README.md file and the md files in the docs/ directory
    - [ ] review and update documentation pages, it need to cover installation, usage, API reference, and examples, ensuring that it is clear, concise, and aligned with the paper's content in particular the methodology section
    - [ ] build and debug the documentation (mkdocs see the Makefile)

- [ ] review the notebooks
    - [ ] read the notebooks in the notebooks/ directory
    - [ ] review and update the notebooks to ensure they are up-to-date with the latest code changes, and that they effectively demonstrate the capabilities of psfzernet, including any new features or improvements mentioned in the paper
    - [ ] create a specific notebook to reproduce the paper's results, if not already available, and ensure that it is well-documented and easy to follow for users who want to replicate the findings
    - [ ] run and debug the notebooks to ensure that they are functioning correctly and efficiently, and that all examples are working as intended
  
- [ ] prepare the code publication
    - [ ] clean all the code, remove any unnecessary files, and ensure that the codebase is well-organized and follows best practices for Python development
